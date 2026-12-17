"""
Figuras de los resultados (results/figuras/), a partir de las evaluaciones de results/analisis/:
cada copia de la red probada en 100 episodios (semillas 0-99, recompensa original, política voraz).
  1. fig1_curvas.png: curva de aprendizaje (copias cada 1000 episodios) de DQN, Dueling, Double + Dueling
     y Q-learning tabular, con las políticas aleatoria y fija como referencia.
  2. fig2_barrido.png: velocidad, choques y retorno de la fase final en los barridos de gamma x peso de la velocidad,
     tasa de aprendizaje y copia de la red objetivo.
Uso: python plot_figuras.py
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt

OUT = "results/figuras"
# colores
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
GRAY = MUTED  # Q-learning tabular

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 10,
                     'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False})


def load_analysis(filename):
    """Filas de results/analisis/<filename> con nombres de campo comunes: exp, seed, copy, reward, crash, speed."""
    with open(f"results/analisis/{filename}", encoding='utf-8') as f:
        rows = json.load(f)
    out = []
    for r in rows:
        out.append({'exp': r.get('exp_name', r.get('label', r.get('experimento'))),
                    'seed': r.get('seed', r.get('semilla')),
                    'copy': r.get('episode', r.get('ep_ck', r.get('copia'))),
                    'reward': r.get('reward', r.get('retorno')),
                    'crash': r.get('crash', r.get('choques %')),
                    'speed': r.get('speed', r.get('velocidad'))})
    return out


def phase(rows, exp, copies):
    """Fase final: media de las copias indicadas en cada semilla; devuelve las medias por semilla."""
    per_seed = {}
    for r in rows:
        if r['exp'] == exp and r['copy'] in copies:
            per_seed.setdefault(r['seed'], []).append(r)
    return {seed: {k: np.mean([r[k] for r in rs]) for k in ('reward', 'crash', 'speed')}
            for seed, rs in per_seed.items()}


def mean_over_seeds(per_seed, key):
    return float(np.mean([v[key] for v in per_seed.values()]))


def fig_curvas():
    """Figura 1: curva de aprendizaje (copias cada 1000 episodios) de los métodos y de los baselines."""
    base = {}
    for name in ['aleatorio', 'fijo']:
        with open(f"results/baselines/{name}.json", encoding='utf-8') as f:
            b = json.load(f)
        base[name] = (np.mean(b['total_reward']), 100 * np.mean(b['crashed']))
    rows = load_analysis('10000ep.json') + load_analysis('batch_qlearning_gamma_vel.json')
    methods = [('DQN', 'oficial HighwayEnv 10000ep', BLUE), ('Dueling DQN', 'Dueling DQN 10000ep', ORANGE),
               ('Double + Dueling', 'Double Dueling DQN 10000ep', AQUA), ('Q-learning tabular', 'qlearning', GRAY)]
    copies = list(range(1000, 10001, 1000))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for label, exp, color in methods:
        for ax, key in [(axes[0], 'reward'), (axes[1], 'crash')]:
            seeds = sorted({r['seed'] for r in rows if r['exp'] == exp})
            m = np.array([[next(r[key] for r in rows if r['exp'] == exp and r['seed'] == s and r['copy'] == c)
                           for c in copies] for s in seeds])
            ax.fill_between(copies, m.mean(0) - m.std(0, ddof=1), m.mean(0) + m.std(0, ddof=1),
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(copies, m.mean(0), color=color, linewidth=1.8, marker='o', markersize=3,
                    label=f"{label} (3 semillas)")
    for ax, k in [(axes[0], 0), (axes[1], 1)]:
        for name, text in [('aleatorio', 'aleatoria'), ('fijo', 'fija (IDLE)')]:
            ax.axhline(base[name][k], color=MUTED, linestyle='--', linewidth=1)
            # etiqueta encima de la línea más alta y debajo de la más baja
            above = base[name][k] >= max(base['aleatorio'][k], base['fijo'][k])
            ax.text(1000, base[name][k] + (0.5 if above else -0.6) * (1 if k == 0 else 3),
                    f"política {text}", color=INK2, ha='left', va='bottom' if above else 'top', fontsize=7.5)
    axes[0].set_ylim(0, 30)
    axes[0].set_ylabel('Retorno medio por episodio')
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel('Episodios con choque (%)')
    for ax in axes:
        ax.set_xlabel('Episodio de entrenamiento')
        ax.set_xticks(copies[1::2])
        ax.grid(axis='y', color=GRID, linewidth=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(f"{OUT}/fig1_curvas.png", dpi=200)
    plt.close(fig)


def fig_barrido():
    """Figura 2: velocidad media (color), choques y retorno de la fase final (copias 6000-8000, 8000 episodios, 3 semillas) en dos barridos.
    Izquierda: rejilla gamma x peso de la velocidad (como la figura 4 de qlearning_II.pdf). La columna 0,4 es el
    barrido de gamma solo; gamma 0,8 con peso 0,4 es el DQN final; el resto de gamma 0,8 no se entrenó.
    Derecha: tasa de aprendizaje y copia de la red objetivo, un valor cada vez."""
    from matplotlib.colors import Normalize
    copies = [6000, 7000, 8000]
    rows = (load_analysis('10000ep.json') + load_analysis('ve_detras_gamma_8000ep.json')
            + load_analysis('batch_qlearning_gamma_vel.json') + load_analysis('learning_rate_target.json'))
    final = ('oficial HighwayEnv 10000ep', None)
    grid_g = ['0,8', '0,9', '0,95', '0,99']
    grid_v = ['0,4', '0,8', '1,5']

    def cell_gv(g, v):
        if g == '0,8':
            return final[0] if v == '0,4' else None
        if v == '0,4':
            return f"gamma {g.replace(',', '.')}"
        return f"gamma {g.replace(',', '.')} vel {v.replace(',', '.')}"

    lr = [('$10^{-4}$', 'lr 0.0001 8000ep'), ('$2{,}5\\cdot10^{-4}$', 'lr 0.00025 8000ep'),
          ('$5\\cdot10^{-4}$', final[0]), ('$10^{-3}$', 'lr 0.001 8000ep'), ('$2\\cdot10^{-3}$', 'lr 0.002 8000ep')]
    target = [('10', 'target 10 8000ep'), ('25', 'target 25 8000ep'), ('50', final[0]),
              ('100', 'target 100 8000ep'), ('250', 'target 250 8000ep')]
    norm = Normalize(vmin=20, vmax=30)
    cmap = plt.get_cmap('Greens')

    def draw(ax, i, j, exp):
        if exp is None:
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor='#f2f1ec', edgecolor='white', linewidth=2))
            ax.text(j + 0.5, i + 0.5, 'no\nentrenado', ha='center', va='center', fontsize=7, color=MUTED)
            return
        ps = phase(rows, exp, copies)
        speed, crash, ret = (mean_over_seeds(ps, k) for k in ('speed', 'crash', 'reward'))
        ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=cmap(norm(speed)), edgecolor='white', linewidth=2))
        if exp == final[0]:
            ax.add_patch(plt.Rectangle((j + 0.05, i + 0.07), 0.9, 0.86, fill=False, edgecolor=INK, linewidth=1.4))
        ink = 'white' if norm(speed) > 0.55 else INK
        ax.text(j + 0.5, i + 0.36, f"{speed:.1f} m/s".replace('.', ','), ha='center', va='center', fontsize=9.5,
                fontweight='bold', color=ink)
        ax.text(j + 0.5, i + 0.62, f"{crash:.0f} % choques", ha='center', va='center', fontsize=6.8, color=ink)
        ax.text(j + 0.5, i + 0.82, f"retorno {ret:.2f}".replace('.', ','), ha='center', va='center', fontsize=6.8,
                color=ink)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={'width_ratios': [3, 5], 'wspace': 0.08})
    for i, g in enumerate(grid_g):
        for j, v in enumerate(grid_v):
            draw(ax1, i, j, cell_gv(g, v))
    ax1.set_xlim(0, 3); ax1.set_ylim(4, 0)
    ax1.set_xticks([j + 0.5 for j in range(3)], labels=grid_v)
    ax1.set_yticks([i + 0.5 for i in range(4)], labels=grid_g)
    ax1.set_xlabel('Peso de la velocidad en la recompensa')
    ax1.set_ylabel('Factor de descuento $\\gamma$')
    # dos tiras (filas 0,6 y 2,6), cada una con su título y sus valores encima
    for row, title, cells in [(0.6, 'Tasa de aprendizaje', lr), (2.6, 'Copia de la red objetivo (pasos)', target)]:
        ax2.text(2.5, row - 0.5, title, ha='center', va='bottom', fontsize=9, color=INK2)
        for j, (label, exp) in enumerate(cells):
            ax2.text(j + 0.5, row - 0.08, label, ha='center', va='bottom', fontsize=8.5, color=INK2)
            draw(ax2, row, j, exp)
    ax2.set_xlim(0, 5); ax2.set_ylim(4, 0)
    ax2.set_xticks([]); ax2.set_yticks([])
    ax1.xaxis.set_ticks_position('top'); ax1.xaxis.set_label_position('top')
    for ax in (ax1, ax2):
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=[ax1, ax2], fraction=0.02, pad=0.01)
    cb.set_label('Velocidad media (m/s)', fontsize=8)
    cb.outline.set_visible(False)
    fig.savefig(f"{OUT}/fig2_barrido.png", dpi=200, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_curvas()
    fig_barrido()
    print(f"Figuras guardadas en {OUT}/")

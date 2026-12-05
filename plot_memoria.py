"""
Figuras del borrador de la memoria (memoria/figuras/), a partir de los resultados guardados.
  1. fig1_barrido.png: barrido gamma x epsilon_min (DQN con los hiperparámetros de la práctica, 500 ep,
     3 semillas). Tres mapas con escalas fijas: retorno (0-30), velocidad (20-30 m/s) y choques (0-100 %).
  2. fig2_curvas_10000ep.png: test inline (retorno y choques) de DQN, Dueling y Double + Dueling con
     10000 episodios (3 semillas): media móvil de 10 tests (500 episodios) y banda entre semillas.
  3. fig3_generalizacion.png: el Dueling de highway probado sin reentrenar en merge y roundabout,
     frente a las políticas aleatoria y fija (results/generalizacion/otros_escenarios.json).
Uso: python plot_memoria.py
"""
import glob
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUT = "memoria/figuras"
# colores: paleta categórica validada (orden fijo) y tinta neutra para ejes, textos y referencias
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
BLUES = LinearSegmentedColormap.from_list('azules', ['#cde2fb', '#86b6ef', '#2a78d6', '#184f95', '#0d366b'])

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 10,
                     'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False})


def load_runs(exp_name):
    runs = []
    for filename in glob.glob("results/train/*.json"):
        with open(filename, encoding='utf-8') as f:
            run = json.load(f)
        if run.get('exp_name') == exp_name:
            runs.append(run)
    return sorted(runs, key=lambda r: r['params'].get('seed', 0))


def fig_barrido():
    cells = {}
    for filename in glob.glob("results/train/*eps_min*.json"):
        with open(filename, encoding='utf-8') as f:
            run = json.load(f)
        h, test = run['hyperparameters'], run['test']
        cells.setdefault((h['gamma'], h['epsilon_min']), []).append(
            (np.mean(test['total_reward']), np.mean(test['mean_speed']), 100 * np.mean(test['crashed'])))
    gammas = sorted({g for g, _ in cells}, reverse=True)
    eps = sorted({e for _, e in cells})
    panels = [('Retorno (máx. ≈ 30)', 0, (0, 30), '{:.1f}'), ('Velocidad (m/s)', 1, (20, 30), '{:.1f}'),
              ('Choques (%)', 2, (0, 100), '{:.0f} %')]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, (title, k, (vmin, vmax), fmt) in zip(axes, panels):
        m = np.array([[np.mean([s[k] for s in cells[(g, e)]]) for e in eps] for g in gammas])
        im = ax.imshow(m, cmap=BLUES, vmin=vmin, vmax=vmax, aspect='auto')
        for i in range(len(gammas)):
            for j in range(len(eps)):
                dark = (m[i, j] - vmin) / (vmax - vmin) > 0.55
                ax.text(j, i, fmt.format(m[i, j]), ha='center', va='center', fontsize=8.5,
                        color='white' if dark else INK)
        ax.set_xticks(range(len(eps)), labels=[str(e) for e in eps])
        ax.set_yticks(range(len(gammas)), labels=[str(g) for g in gammas])
        ax.set_xlabel('ε mínimo')
        ax.set_title(title, loc='left', color=INK)
        ax.spines[:].set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).outline.set_visible(False)
    axes[0].set_ylabel('γ')
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_barrido.png", dpi=200)
    plt.close(fig)


def moving_average(x, w=10):
    return np.convolve(x, np.ones(w) / w, mode='valid')


def fig_curvas():
    baselines = {}
    for name in ['aleatorio', 'fijo']:
        with open(f"results/baselines/{name}.json") as f:
            baselines[name] = np.mean(json.load(f)['total_reward'])
    methods = [('DQN', 'oficial HighwayEnv 10000ep', BLUE), ('Dueling', 'Dueling DQN 10000ep', ORANGE),
               ('Double + Dueling', 'Double Dueling DQN 10000ep', AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for label, exp_name, color in methods:
        runs = load_runs(exp_name)
        episodes = np.array(runs[0]['inline_test']['episode'])
        for ax, key, scale in [(axes[0], 'mean_reward', 1), (axes[1], 'crash_rate', 100)]:
            curves = np.array([moving_average(scale * np.array(r['inline_test'][key])) for r in runs])
            x = episodes[len(episodes) - curves.shape[1]:]
            ax.fill_between(x, curves.min(0), curves.max(0), color=color, alpha=0.15, linewidth=0)
            ax.plot(x, curves.mean(0), color=color, linewidth=2, label=label)
    axes[0].axhline(baselines['fijo'], color=MUTED, linestyle='--', linewidth=1)
    axes[0].text(10000, baselines['fijo'] + 0.3, 'política fija (IDLE)', color=INK2, ha='right', fontsize=8)
    axes[0].set_ylim(10, 28)
    axes[0].set_title('Retorno en el test inline', loc='left', color=INK)
    axes[1].set_ylim(0, 50)
    axes[1].set_title('Choques en el test inline (%)', loc='left', color=INK)
    for ax in axes:
        ax.set_xlabel('Episodio de entrenamiento')
        ax.grid(axis='y', color=GRID, linewidth=0.6)
        ax.legend(frameon=False, loc='upper left' if ax is axes[0] else 'upper right')
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_curvas_10000ep.png", dpi=200)
    plt.close(fig)


def fig_generalizacion():
    with open("results/generalizacion/otros_escenarios.json") as f:
        out = json.load(f)
    scenarios = [('highway-fast', 'highway\n(entrenado aquí)'), ('merge', 'merge'),
                 ('roundabout (tal cual)', 'rotonda\n(obs. propia)'), ('roundabout (obs highway)', 'rotonda\n(obs. de highway)')]
    agents = [('Dueling', 'Dueling (3 semillas)', ORANGE), ('aleatorio', 'aleatoria', '#c3c2b7'),
              ('fijo IDLE', 'fija (IDLE)', MUTED)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    width = 0.26
    for k, (agent, label, color) in enumerate(agents):
        for ax, metric, scale in [(axes[0], 'crashed', 100), (axes[1], 'speed', 1)]:
            means, sds = [], []
            for sc, _ in scenarios:
                vals = [scale * np.mean([e[metric] for e in eps]) for n, s, eps in out if s == sc and n.startswith(agent)]
                means.append(np.mean(vals)); sds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0)
            x = np.arange(len(scenarios)) + (k - 1) * width
            ax.bar(x, means, width - 0.03, color=color, label=label, yerr=sds if agent == 'Dueling' else None,
                   error_kw={'ecolor': INK2, 'elinewidth': 1, 'capsize': 2})
    axes[0].set_title('Choques (%)', loc='left', color=INK)
    axes[0].set_ylim(0, 105)
    axes[1].set_title('Velocidad media (m/s)', loc='left', color=INK)
    for ax in axes:
        ax.set_xticks(range(len(scenarios)), labels=[l for _, l in scenarios], fontsize=8)
        ax.grid(axis='y', color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_generalizacion.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_barrido()
    fig_curvas()
    fig_generalizacion()
    print(f"Figuras guardadas en {OUT}/")

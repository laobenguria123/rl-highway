"""
Figuras del borrador de la memoria (memoria/figuras/), a partir de los resultados guardados.
  1. fig2_curvas_10000ep.png: test inline (retorno y choques) de DQN, Dueling y Double + Dueling con
     10000 episodios (3 semillas): media móvil de 10 tests (500 episodios) y banda entre semillas.
  2. fig3_generalizacion.png: el Dueling de highway probado sin reentrenar en merge y roundabout,
     frente a las políticas aleatoria y fija (results/generalizacion/otros_escenarios.json).
Uso: python plot_memoria.py
"""
import glob
import json
import os
import numpy as np
import matplotlib.pyplot as plt

OUT = "memoria/figuras"
# colores: paleta categórica validada (orden fijo) y tinta neutra para ejes, textos y referencias
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#898781', '#e1e0d9'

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
    fig_curvas()
    fig_generalizacion()
    print(f"Figuras guardadas en {OUT}/")

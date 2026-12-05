"""
    Mapa de calor del barrido gamma x epsilon_min (highway_train_multi.py), como el de alfa x gamma
    de la práctica: lunar_lander_train_opt.py (qlearning_2_partA) y figura 4 de qlearning_II.pdf (pág. 9).
    Cada casilla es la media de las semillas de esa combinación en el test final (100 episodios):
      - el color y el número grande: retorno medio,
      - debajo: velocidad media y % de choques, que explican el retorno.
    Se guarda en results/heatmap_gamma_epsilon_min.png (para la memoria) y se muestra.
"""
import glob
import json
import numpy as np
import matplotlib.pyplot as plt


def load_sweep():
    """
    Lee los entrenamientos del barrido (los que tienen 'eps_min' en el nombre) y los agrupa
    por (gamma, epsilon_min). Devuelve, para cada combinación, la lista de sus semillas.
    """
    cells = {}
    for filename in glob.glob("results/train/*eps_min*.json"):
        with open(filename) as f:
            run = json.load(f)
        h = run['hyperparameters']
        test = run['test']
        cells.setdefault((h['gamma'], h['epsilon_min']), []).append(
            {'reward': np.mean(test['total_reward']),
             'speed': np.mean(test['mean_speed']),
             'crashes': 100 * np.mean(test['crashed'])})
    return cells


def plot_heatmap(show=True):
    cells = load_sweep()
    gammas = sorted({g for g, _ in cells})
    epsilon_mins = sorted({e for _, e in cells})
    # matriz de retornos medios: filas = gamma, columnas = epsilon_min
    rewards = np.full((len(gammas), len(epsilon_mins)), np.nan)
    for i, gamma in enumerate(gammas):
        for j, epsilon_min in enumerate(epsilon_mins):
            seeds = cells.get((gamma, epsilon_min), [])
            if seeds:
                rewards[i, j] = np.mean([s['reward'] for s in seeds])

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(rewards, cmap='viridis')
    fig.colorbar(im, ax=ax, label='Retorno medio (test final, 100 episodios)')
    ax.set_xticks(range(len(epsilon_mins)), labels=[str(e) for e in epsilon_mins])
    ax.set_yticks(range(len(gammas)), labels=[str(g) for g in gammas])
    ax.set_xlabel('epsilon_min')
    ax.set_ylabel('gamma')
    # texto de cada casilla (como en la práctica): retorno ± desviación, velocidad y choques
    for i, gamma in enumerate(gammas):
        for j, epsilon_min in enumerate(epsilon_mins):
            seeds = cells.get((gamma, epsilon_min), [])
            if not seeds:
                continue
            reward_values = [s['reward'] for s in seeds]
            text = (f"{np.mean(reward_values):.2f} ± {np.std(reward_values, ddof=1):.2f}\n"
                    f"{np.mean([s['speed'] for s in seeds]):.1f} m/s\n"
                    f"{np.mean([s['crashes'] for s in seeds]):.0f} % choques")
            # texto blanco sobre casillas oscuras y negro sobre claras, para que se lea
            dark = rewards[i, j] < np.nanmean(rewards)
            ax.text(j, i, text, ha='center', va='center', fontsize=9, color='white' if dark else 'black')
    n_seeds = max(len(seeds) for seeds in cells.values())
    ax.set_title(f"DQN en highway-fast-v0: barrido gamma x epsilon_min\n(media de {n_seeds} semillas, 500 episodios)")
    fig.tight_layout()
    fig.savefig("results/heatmap_gamma_epsilon_min.png", dpi=200)
    print("Guardado: results/heatmap_gamma_epsilon_min.png")
    if show:
        plt.show()


if __name__ == "__main__":
    plot_heatmap()

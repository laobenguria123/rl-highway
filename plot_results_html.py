"""
    Página web con todos los entrenamientos guardados en results/train, para compararlos.
    Mismo esquema que plot_results_html.py de la práctica (qlearning_2_partB): lee todos los .json,
    hace una tabla con los hiperparámetros y los resultados, y dibuja las curvas superpuestas.
    Cambios para highway:
      - una tabla más, agrupada por experimento: media ± desviación de sus semillas (la que se usa para decidir),
      - en la tabla por entrenamiento, el test final (retorno, choques, velocidad),
      - una sola gráfica: el retorno de los tests inline, una curva por experimento (media de sus semillas).
    Se guarda en results/highway_DQN_experiments.html y se abre en el navegador.
    Uso: python plot_results_html.py
"""
import glob
import json
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import gymnasium as gym
import highway_env  # registra los entornos de highway en gymnasium
from agents.dqn import DQNAgent, PRACTICA_PARAMS
from highway_train import load_baselines


def load_runs():
    """Lee todos los entrenamientos de results/train, ordenados por fecha."""
    runs = []
    for filename in sorted(glob.glob("results/train/*.json")):
        with open(filename) as f:
            data = json.load(f)
        # los primeros entrenamientos (antes de entrenar varios a la vez) no guardaban exp_name
        data.setdefault('exp_name', 'DQN base')
        # ni todos los hiperparámetros: se reconstruyen creando un agente con sus params.
        # Se entrenaron cuando los valores por defecto eran los de la práctica (PRACTICA_PARAMS)
        if 'hyperparameters' not in data:
            params = {**PRACTICA_PARAMS, **data['params']}
            data['hyperparameters'] = DQNAgent(gym.make("highway-fast-v0"), params).get_params()
        runs.append(data)
    return runs


def mean_std(values, decimals=2):
    """Texto 'media ± desviación' (desviación típica muestral; con una sola semilla, solo la media)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return f"{values.mean():.{decimals}f}"
    return f"{values.mean():.{decimals}f} ± {values.std(ddof=1):.{decimals}f}"


def first_zero_crashes(run):
    """Episodio del primer test inline sin choques (None si no llega): cuándo aprende."""
    for episode, crash_rate in zip(run['inline_test']['episode'], run['inline_test']['crash_rate']):
        if crash_rate == 0:
            return episode
    return None


def build_experiments_table(fig, runs, row):
    """Una fila por experimento: media ± desviación de sus semillas (el resumen para decidir)."""
    experiments = {}
    for run in runs:
        experiments.setdefault(run['exp_name'], []).append(run)
    columns = {'Experimento': [], 'Cambia': [], 'Semillas': [], 'Retorno (test final)': [],
               'Choques % (test final)': [], 'Velocidad m/s (test final)': [], 'Aprende en el episodio': []}
    for exp_name, exp_runs in experiments.items():
        changes = {k: v for k, v in exp_runs[0]['params'].items() if k != 'seed'}
        learned = [first_zero_crashes(run) for run in exp_runs]
        columns['Experimento'].append(f"<b>{exp_name}</b>")
        columns['Cambia'].append(str(changes) if changes else '(nada: hiperparámetros de la práctica)')
        columns['Semillas'].append(str(sorted(run['params'].get('seed', 0) for run in exp_runs)))
        columns['Retorno (test final)'].append(mean_std([np.mean(r['test']['total_reward']) for r in exp_runs]))
        columns['Choques % (test final)'].append(mean_std([100 * np.mean(r['test']['crashed']) for r in exp_runs], 1))
        columns['Velocidad m/s (test final)'].append(mean_std([np.mean(r['test']['mean_speed']) for r in exp_runs]))
        columns['Aprende en el episodio'].append(', '.join('nunca' if e is None else str(e) for e in learned))
    fig.add_trace(go.Table(header=dict(values=[f"<b>{c}</b>" for c in columns], fill_color='paleturquoise', align='left'),
                           cells=dict(values=list(columns.values()), fill_color='lavender', align='left')),
                  row=row, col=1)


def build_runs_table(fig, runs, row):
    """Una fila por entrenamiento, como la tabla de la práctica (hiperparámetros + resultado)."""
    columns = {'Experimento': [], 'Semilla': [], 'Fecha': [], 'Gamma': [], 'Learning rate': [], 'Red': [],
               'Batch': [], 'Memoria': [], 'Copia Q→Q̂ (pasos)': [], 'Epsilon %': [], 'Episodios': [],
               'Retorno (test final)': [], 'Choques %': [], 'Velocidad m/s': []}
    for run in runs:
        h = run['hyperparameters']
        test = run['test']
        columns['Experimento'].append(run['exp_name'])
        columns['Semilla'].append(h['seed'])
        columns['Fecha'].append(run['time_string'])
        columns['Gamma'].append(h['gamma'])
        columns['Learning rate'].append(h['learning_rate'])
        columns['Red'].append(str(tuple(h['hidden_layer_sizes'])))
        columns['Batch'].append(h['batch_size'])
        columns['Memoria'].append(h['replay_buffer_size'])
        columns['Copia Q→Q̂ (pasos)'].append(h['target_update_freq'])
        columns['Epsilon %'].append(h['epsilon_percentage'])
        columns['Episodios'].append(run['total_episodes'])
        columns['Retorno (test final)'].append(f"{np.mean(test['total_reward']):.2f} ± {np.std(test['total_reward']):.2f}")
        columns['Choques %'].append(f"{100 * np.mean(test['crashed']):.0f}")
        columns['Velocidad m/s'].append(f"{np.mean(test['mean_speed']):.1f}")
    fig.add_trace(go.Table(header=dict(values=[f"<b>{c}</b>" for c in columns], fill_color='paleturquoise', align='left'),
                           cells=dict(values=list(columns.values()), fill_color='lavender', align='left')),
                  row=row, col=1)


def build_results_graph(fig, runs, baselines, row):
    """
    Una curva por experimento: el retorno del test inline, en media sobre sus semillas.
    Al pasar el ratón se ve también la desviación entre semillas.
    """
    experiments = {}
    for run in runs:
        experiments.setdefault(run['exp_name'], []).append(run)
    for name, exp_runs in experiments.items():
        # las semillas de un experimento hacen el test inline en los mismos episodios;
        # si alguna tiene menos (p. ej. menos episodios), se usan solo los episodios comunes
        n_tests = min(len(run['inline_test']['episode']) for run in exp_runs)
        episodes = exp_runs[0]['inline_test']['episode'][:n_tests]
        rewards = np.array([run['inline_test']['mean_reward'][:n_tests] for run in exp_runs])  # semillas x tests
        mean = rewards.mean(axis=0)
        std = rewards.std(axis=0, ddof=1) if len(exp_runs) > 1 else np.zeros(n_tests)
        fig.add_trace(go.Scatter(x=episodes, y=mean, mode='lines+markers', name=f"{name} ({len(exp_runs)} semillas)",
                                 customdata=std,
                                 hovertemplate=name + "<br>Episodio %{x}<br>Retorno %{y:.2f} ± %{customdata:.2f}<extra></extra>"),
                      row=row, col=1)
    # baselines como referencia en la gráfica de retorno
    for name, dash in [('aleatorio', 'dot'), ('fijo', 'dash')]:
        if name in baselines:
            fig.add_hline(y=float(np.mean(baselines[name]['total_reward'])), line_dash=dash, line_color='gray',
                          annotation_text=f"baseline {name}", row=row, col=1)


def build_results_html(show=True):
    runs = load_runs()
    fig = make_subplots(rows=3, cols=1, vertical_spacing=0.05, row_heights=[0.2, 0.35, 0.45],
                        specs=[[{"type": "table"}], [{"type": "table"}], [{"type": "scatter"}]],
                        subplot_titles=["Resumen por experimento (media ± desviación entre semillas)",
                                        "Todos los entrenamientos",
                                        "Test inline: retorno (media de las semillas de cada experimento)"])
    build_experiments_table(fig, runs, row=1)
    build_runs_table(fig, runs, row=2)
    build_results_graph(fig, runs, load_baselines(), row=3)
    fig.update_xaxes(title_text="Episodio de entrenamiento", row=3, col=1)
    fig.update_yaxes(title_text="Retorno", row=3, col=1)
    fig.update_layout(title="DQN en highway-fast-v0: comparación de experimentos", height=1500, font=dict(size=13))
    fig.write_html("results/highway_DQN_experiments.html")
    print(f"{len(runs)} entrenamientos. Página guardada en results/highway_DQN_experiments.html")
    if show:
        fig.show()


if __name__ == "__main__":
    build_results_html()

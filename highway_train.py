"""
    Entrena los experimentos de una sección de configs/*.yml (como lunar_lander_train_multi.py de la práctica):
        python highway_train.py dqn_final
        python highway_train.py batch --procesos 12
        python highway_train.py batch --solo "batch 64 8000ep"
        python highway_train.py --lista           (las secciones que hay)
    Cada experimento se entrena con cada semilla, varios a la vez. Al terminar cada uno se guarda el modelo,
    se hace el test final (100 episodios, semillas 0-99) y se dibuja la figura de la práctica.
    La salida de cada entrenamiento va a results/logs/.
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")  # las figuras se guardan en archivo, sin abrir ventanas
import argparse
import datetime
import glob
import json
import multiprocessing
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import yaml
from tqdm import tqdm
import gymnasium as gym
import highway_env  # registra los entornos de highway en gymnasium
from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from agents.qlearning import QLearningAgent
from highway_baselines import print_summary

AGENTS = {'dqn': DQNAgent, 'ppo': PPOAgent, 'qlearning': QLearningAgent}
CONFIG_DIR = 'configs'
# claves de un experimento que no son hiperparámetros del agente, sino del entrenamiento o la evaluación
TRAINING_KEYS = ('total_episodes', 'epsilon_min_episode', 'checkpoint_every', 'semillas', 'evaluacion')


def moving_average(values, window):
    """Media móvil de `window` episodios (filtro del ejercicio 5.4 de la práctica)."""
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode='valid')


def load_baselines():
    """Resultados de highway_baselines.py, si existen."""
    baselines = {}
    for name in ['aleatorio', 'fijo']:
        filename = f"results/baselines/{name}.json"
        if os.path.exists(filename):
            with open(filename) as f:
                baselines[name] = json.load(f)
    return baselines


def plot_results(results, baselines, filename, window=50, show=True):
    """Los 3 paneles de la práctica (entrenamiento, epsilon, test inline) y uno más con los choques."""
    train = results['train']
    inline_test = results['inline_test']
    filtered_episodes = train['episode'][len(train['episode']) - len(moving_average(train['total_reward'], window)):]

    fig, axes = plt.subplots(4, 1, figsize=(9, 11), sharex=True)
    # 1) retorno de entrenamiento, filtrado
    axes[0].plot(train['episode'], train['total_reward'], color='lightgray', label='por episodio')
    axes[0].plot(filtered_episodes, moving_average(train['total_reward'], window), color='tab:blue',
                 label=f'media de {window} episodios')
    axes[0].set_ylabel('Retorno (train)')
    axes[0].legend()
    # 2) epsilon (en PPO, la entropía de la política)
    exploration = 'epsilon' if 'epsilon' in train else 'entropy'
    axes[1].plot(train['episode'], train[exploration], color='tab:orange')
    axes[1].set_ylabel('epsilon' if exploration == 'epsilon' else 'entropía de la política')
    # 3) test inline
    axes[2].errorbar(inline_test['episode'], inline_test['mean_reward'], yerr=inline_test['std_reward'],
                     marker='o', capsize=3, color='tab:green', label='test inline (media ± desv.)')
    # baselines como referencia
    for name, color in [('aleatorio', 'tab:red'), ('fijo', 'tab:purple')]:
        if name in baselines:
            axes[2].axhline(np.mean(baselines[name]['total_reward']), color=color, linestyle='--',
                            label=f'baseline {name}')
    axes[2].set_ylabel('Retorno (test)')
    axes[2].legend()
    # 4) choques
    axes[3].plot(filtered_episodes, 100 * moving_average(train['crashed'], window), color='tab:blue',
                 label=f'train (media de {window})')
    axes[3].plot(inline_test['episode'], 100 * np.array(inline_test['crash_rate']), marker='o',
                 color='tab:green', label='test inline')
    axes[3].set_ylabel('Choques (%)')
    axes[3].set_ylim(0, 105)
    axes[3].set_xlabel('Episodio de entrenamiento')
    axes[3].legend()
    fig.suptitle(results['experiment_name'])
    fig.tight_layout()
    fig.savefig(filename)
    if show:
        plt.show()
    plt.close(fig)


class LaneChangePenalty(gym.Wrapper):
    """
    Resta `penalty` cada vez que el agente cambia de carril (acciones 0 y 2). En highway-fast-v0
    cambiar de carril no cuesta nada, y la mayoría de los choques del Dueling eran al cambiar de carril.
    """
    def __init__(self, env, penalty):
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        if action in (0, 2):
            reward -= self.penalty
        return state, reward, terminated, truncated, info


class CrashPenalty(gym.Wrapper):
    """
    Resta `penalty` en el paso del choque. Con la recompensa normalizada, chocar da >= 0 (solo acaba el
    episodio), y cambiar 'collision_reward' no basta porque la normalización lo compensa.
    """
    def __init__(self, env, penalty):
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        if info['crashed']:
            reward -= self.penalty
        return state, reward, terminated, truncated, info


def observation_settings(see_behind=False, vehicles_count=5):
    """
    Configuración de la observación para gym.make. Con los valores por defecto devuelve {} (el entorno
    queda como siempre). vehicles_count cuenta al agente: 5 = el agente y los 4 coches más cercanos.
    """
    if not see_behind and vehicles_count == 5:
        return {}
    observation = {'type': 'Kinematics', 'vehicles_count': vehicles_count}
    if see_behind:
        observation['see_behind'] = True
    return {'observation': observation}


def read_config_file(folder=CONFIG_DIR):
    """Todas las secciones de todos los ficheros de configs/ (una 'base' puede estar en otro fichero)."""
    sections = {}
    for filename in sorted(glob.glob(os.path.join(folder, '*.yml'))):
        with open(filename, encoding='utf-8') as f:
            for name, section in yaml.safe_load(f).items():
                if name in sections:
                    raise SystemExit(f"La sección '{name}' está repetida ({filename})")
                sections[name] = section
    return sections


def load_config(name, all_config=None):
    """Una sección. Si lleva 'base', parte de esa otra sección y cambia solo lo que escribe."""
    all_config = all_config or read_config_file()
    if name not in all_config:
        raise SystemExit(f"No hay ninguna sección '{name}' en {CONFIG_DIR}/. Hay: {', '.join(all_config)}")
    config = dict(all_config[name])
    base = load_config(config['base'], all_config) if 'base' in config else {}
    config['hiperparametros'] = {**base.get('hiperparametros', {}), **config.get('hiperparametros', {})}
    config['entrenamiento'] = {**base.get('entrenamiento', {}), **config.get('entrenamiento', {})}
    config.setdefault('experimentos', base.get('experimentos', []))
    config.setdefault('evaluacion', {})
    return config


def list_sections():
    """Las secciones de la configuración con su primer experimento."""
    for name, section in read_config_file().items():
        experiments = section.get('experimentos', [])
        what = f"{len(experiments)} experimento(s): {experiments[0]['exp_name']}..." if experiments else ''
        print(f"  {name:22s} {what}")


def experiment_settings(config, experiment):
    """Hiperparámetros del agente (params) y del entrenamiento (training) de un experimento."""
    training = {**config['entrenamiento'], **{k: v for k, v in experiment.items() if k in TRAINING_KEYS}}
    params = {**config['hiperparametros'],
              **{k: v for k, v in experiment.items() if k not in TRAINING_KEYS and k != 'exp_name'}}
    # el agente usa el porcentaje de episodios (como la práctica), no el episodio
    if 'epsilon_min_episode' in training:
        params['epsilon_percentage'] = training['epsilon_min_episode'] / training['total_episodes']
    params['checkpoint_every'] = training.get('checkpoint_every', 0)
    return params, training


def make_jobs(config, only=None):
    """Una tarea (experimento, semilla) por entrenamiento. only: entrenar solo el experimento con ese nombre."""
    jobs = []
    for experiment in config['experimentos']:
        if only and experiment['exp_name'] != only:
            continue
        params, training = experiment_settings(config, experiment)
        # lo que cambia en este experimento (se guarda en el .json)
        changes = {k: v for k, v in experiment.items() if k not in TRAINING_KEYS and k != 'exp_name'}
        for seed in training['semillas']:
            jobs.append((experiment['exp_name'], {**params, 'seed': seed}, training['total_episodes'],
                         {**changes, 'seed': seed}))
    return jobs


def make_environments(params):
    """
    Entorno de entrenamiento y entorno de test. Los cambios de recompensa (env_config y castigos) solo van
    en el de entrenamiento; los de la observación, en los dos (la red tiene que ver lo mismo).
    """
    observation_config = observation_settings(params.get('see_behind', False), params.get('vehicles_count', 5))
    environment = gym.make("highway-fast-v0", config={**params.get('env_config', {}), **observation_config})
    if params.get('lane_change_penalty', 0):
        environment = LaneChangePenalty(environment, params['lane_change_penalty'])
    if params.get('crash_penalty', 0):
        environment = CrashPenalty(environment, params['crash_penalty'])
    test_environment = gym.make("highway-fast-v0", config=observation_config)
    return environment, test_environment


def train_one(exp_name, params, total_episodes, changes, show_plot=False):
    """Un entrenamiento: un experimento con una semilla (params ya lleva 'seed')."""
    environment, test_environment = make_environments(params)
    agent = AGENTS[params.get('agent', 'dqn')](environment=environment, params=params,
                                                test_environment=test_environment)
    # las copias intermedias llevan la hora de inicio; el modelo final, la de fin
    file_name = f"{exp_name.replace(' ', '_')}_s{params['seed']}"
    start_string = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results = agent.train(total_episodes=total_episodes,
                          checkpoint_prefix=f"results/models/checkpoints/{start_string}_{file_name}")

    # test final: semillas 0-99, como los baselines
    test_results = agent.test(total_episodes=100, print_info=False)
    print()
    print_summary(params.get('agent', 'dqn').upper(), test_results)
    baselines = load_baselines()
    for name, baseline_results in baselines.items():
        print_summary(name, baseline_results)

    # nombre: fecha y hora (como Results.save de la práctica), experimento y semilla
    time_string = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{time_string}_{file_name}"
    model_extension = getattr(agent, 'model_extension', '.pt')   # .pkl para Q-learning
    agent.save_model(filename=f"results/models/{run_name}{model_extension}")
    results['experiment_name'] = f"{exp_name} {changes}"
    results['exp_name'] = exp_name
    results['time_string'] = time_string
    results['params'] = changes                         # lo que cambia en este experimento
    results['hyperparameters'] = agent.get_params()     # todos, también los de por defecto
    results['total_episodes'] = total_episodes
    results['test'] = test_results
    os.makedirs("results/train", exist_ok=True)
    with open(f"results/train/{run_name}.json", "w") as f:
        json.dump(results, f)
    print(f"Guardado: results/models/{run_name}{model_extension} y results/train/{run_name}.json")

    plot_results(results, baselines, filename=f"results/train/{run_name}.png", show=show_plot)
    environment.close()
    test_environment.close()


def run_job(job):
    """Un entrenamiento en un proceso aparte, con su salida en results/logs/."""
    exp_name, params, total_episodes, changes = job
    # un núcleo por proceso, para que los entrenamientos no se quiten CPU entre ellos
    torch.set_num_threads(1)
    os.makedirs("results/logs", exist_ok=True)
    start = time.time()
    with open(f"results/logs/{exp_name.replace(' ', '_')}_s{params['seed']}.txt", "w", encoding="utf-8") as log:
        sys.stdout = log
        sys.stderr = log
        train_one(exp_name, params, total_episodes, changes)
    return f"{exp_name} (semilla {params['seed']}): {(time.time() - start) / 60:.1f} min"


def train_config(name, processes=None, only=None):
    jobs = make_jobs(load_config(name), only)
    # por defecto, 6 a la vez (8 núcleos, se dejan 2 libres)
    processes = processes or min(len(jobs), 6)
    print(f"{name}: {len(jobs)} entrenamientos, {processes} a la vez. "
          f"El detalle de cada uno, en results/logs/")
    if processes == 1:
        # uno detrás de otro, con la salida por pantalla
        for exp_name, params, total_episodes, changes in jobs:
            train_one(exp_name, params, total_episodes, changes)
        return
    with multiprocessing.Pool(processes) as pool:
        for message in tqdm(pool.imap_unordered(run_job, jobs), total=len(jobs),
                            desc='Entrenamientos', colour='green'):
            tqdm.write(f"Terminado: {message}")


if __name__ == "__main__":
    # en Windows, todo lo que lanza procesos tiene que ir dentro de este if
    parser = argparse.ArgumentParser(description="Entrena los experimentos de una sección de configs/")
    parser.add_argument('seccion', nargs='?', default='dqn_final', help="sección de configs/ (por defecto dqn_final)")
    parser.add_argument('--lista', action='store_true', help="ver las secciones de configs/")
    parser.add_argument('-p', '--procesos', type=int, default=None,
                        help="entrenamientos a la vez (por defecto, hasta 6; 1 = por pantalla)")
    parser.add_argument('--solo', default=None, help="entrenar solo el experimento con este exp_name")
    args = parser.parse_args()
    if args.lista:
        list_sections()
    else:
        train_config(args.seccion, args.procesos, args.solo)

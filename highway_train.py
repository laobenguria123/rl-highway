"""
    Entrena los experimentos de una sección de la configuración (configs/*.yml), como lunar_lander_train.py y
    lunar_lander_train_multi.py de la práctica, pero sin hiperparámetros escritos en el código:
        python highway_train.py dqn_final
        python highway_train.py batch --procesos 12
        python highway_train.py batch --solo "batch 64 8000ep"
        python highway_train.py --lista           (las secciones que hay)
    Cada experimento de la sección se entrena con cada una de sus semillas, varios a la vez (un proceso cada uno).
    Al terminar cada entrenamiento:
      1. guarda el modelo y los resultados (results/models y results/train),
      2. hace un test final de 100 episodios (semillas 0-99) y lo compara con los baselines,
      3. dibuja la figura de la práctica (figuras 2 y 3 de qlearning_II.pdf, pág. 8):
         recompensa de entrenamiento filtrada, epsilon y test inline, y además los choques.
    Lo que imprimiría cada entrenamiento va a results/logs/<experimento>_s<semilla>.txt.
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
# claves de un experimento que no son hiperparámetros del agente, sino de cómo se entrena o se evalúa
CONFIG_DIR = 'configs'
TRAINING_KEYS = ('total_episodes', 'epsilon_min_episode', 'checkpoint_every', 'semillas', 'evaluacion')


def moving_average(values, window):
    """
    Filtro del ejercicio 5.4 (filter=True): media de ventana deslizante hecha con una convolución.
    Cada punto pasa a ser la media de los `window` episodios que lo rodean.
    """
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode='valid')


def load_baselines():
    """Lee los resultados guardados por highway_baselines.py (si existen)."""
    baselines = {}
    for name in ['aleatorio', 'fijo']:
        filename = f"results/baselines/{name}.json"
        if os.path.exists(filename):
            with open(filename) as f:
                baselines[name] = json.load(f)
    return baselines


def plot_results(results, baselines, filename, window=50, show=True):
    """
    Figura de 4 paneles: los 3 de la práctica (entrenamiento filtrado, epsilon, test inline)
    y uno más con el porcentaje de choques, que en highway importa tanto como el retorno.
    """
    train = results['train']
    inline_test = results['inline_test']
    # la media filtrada empieza en el episodio window-1 (antes no hay suficientes episodios)
    filtered_episodes = train['episode'][len(train['episode']) - len(moving_average(train['total_reward'], window)):]

    fig, axes = plt.subplots(4, 1, figsize=(9, 11), sharex=True)
    # 1) recompensa de entrenamiento: ruidosa (incluye acciones al azar), por eso se filtra
    axes[0].plot(train['episode'], train['total_reward'], color='lightgray', label='por episodio')
    axes[0].plot(filtered_episodes, moving_average(train['total_reward'], window), color='tab:blue',
                 label=f'media de {window} episodios')
    axes[0].set_ylabel('Retorno (train)')
    axes[0].legend()
    # 2) epsilon: cuánto explora el agente en cada episodio
    # (PPO no tiene epsilon: explora con su propia política; se dibuja su entropía media por episodio)
    exploration = 'epsilon' if 'epsilon' in train else 'entropy'
    axes[1].plot(train['episode'], train[exploration], color='tab:orange')
    axes[1].set_ylabel('epsilon' if exploration == 'epsilon' else 'entropía de la política')
    # 3) test inline: política voraz, siempre el mismo tráfico. Es la medida del aprendizaje
    axes[2].errorbar(inline_test['episode'], inline_test['mean_reward'], yerr=inline_test['std_reward'],
                     marker='o', capsize=3, color='tab:green', label='test inline (media ± desv.)')
    # líneas de referencia: los baselines (lo que se consigue "gratis")
    for name, color in [('aleatorio', 'tab:red'), ('fijo', 'tab:purple')]:
        if name in baselines:
            axes[2].axhline(np.mean(baselines[name]['total_reward']), color=color, linestyle='--',
                            label=f'baseline {name}')
    axes[2].set_ylabel('Retorno (test)')
    axes[2].legend()
    # 4) choques: en entrenamiento (filtrado) y en los tests inline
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
    plt.close(fig)  # liberar la memoria de la figura (importante si se entrenan muchos seguidos)


class LaneChangePenalty(gym.Wrapper):
    """
    Resta `penalty` a la recompensa en cada paso en el que el agente pide cambiar de carril
    (acciones 0 = LANE_LEFT y 2 = LANE_RIGHT). En highway-fast-v0 cambiar de carril no cuesta nada:
    'lane_change_reward' está en la configuración (highway_env.py, línea 47) pero _rewards no lo usa.
    En merge y roundabout la librería sí lo usa, con -0.05 (merge_env.py, línea 35; roundabout_env.py,
    línea 34). Motivo: el 81 % de los choques del Dueling es en un paso con cambio de carril
    (RESULTADOS.md, diagnóstico del 2026-12-01).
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
    Resta `penalty` a la recompensa en el paso en el que el agente choca. Con la recompensa normalizada
    de highway-fast-v0, el paso del choque da >= 0 (highway_env.py, líneas 110-118): chocar no resta,
    solo acaba el episodio, y el agente aprende a arriesgar (RESULTADOS.md, 2026-12-02). Para castigar
    el choque no basta con cambiar 'collision_reward' en la configuración, porque la normalización usa
    ese mismo valor como mínimo. Objetivo: un conductor prudente frente al agresivo.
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
    Configuración de la observación para gym.make. Con los valores por defecto (see_behind=False y
    vehicles_count=5, los de la librería: observation.py, líneas 164 y 170) devuelve {}: el entorno queda
    exactamente como siempre. Si no, hay que dar el diccionario 'observation' entero, porque configure()
    lo sustituye, no lo mezcla (abstract.py, línea 129); por defecto solo lleva {'type': 'Kinematics'}
    (abstract.py, línea 110), así que no se pierde nada. También lo usan highway_test.py y highway_evaluate.py.
    vehicles_count: coches de la observación CONTANDO al agente (5 = el agente y los 4 más cercanos).
    La librería coge los vehicles_count - 1 más cercanos (observation.py, línea 244): con see_behind=True,
    los de detrás compiten por esos huecos con los de delante (idea del 2026-12-08: dar más huecos).
    """
    if not see_behind and vehicles_count == 5:
        return {}
    observation = {'type': 'Kinematics', 'vehicles_count': vehicles_count}
    if see_behind:
        observation['see_behind'] = True
    return {'observation': observation}


def read_config_file(folder=CONFIG_DIR):
    """
    Todas las secciones de todos los ficheros de configs/, en un solo diccionario. Están repartidas por
    tema (métodos, hiperparámetros, recompensa...), pero una 'base' puede estar en otro fichero, así que
    se leen todos. Un nombre de sección no se puede repetir.
    """
    sections = {}
    for filename in sorted(glob.glob(os.path.join(folder, '*.yml'))):
        with open(filename, encoding='utf-8') as f:
            for name, section in yaml.safe_load(f).items():
                if name in sections:
                    raise SystemExit(f"La sección '{name}' está repetida ({filename})")
                sections[name] = section
    return sections


def load_config(name, all_config=None):
    """
    Una sección de la configuración. Si lleva 'base' (el nombre de otra sección), parte de los hiperparámetros
    y del entrenamiento de la base y los cambia por los suyos. Así cada barrido solo escribe lo que cambia
    respecto al DQN final, como pide la práctica: un hiperparámetro cada vez.
    """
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
    """Las secciones de la configuración con su primer experimento, para no tener que abrir los ficheros."""
    for name, section in read_config_file().items():
        experiments = section.get('experimentos', [])
        what = f"{len(experiments)} experimento(s): {experiments[0]['exp_name']}..." if experiments else ''
        print(f"  {name:22s} {what}")


def experiment_settings(config, experiment):
    """
    Junta, para un experimento del YAML, los hiperparámetros del agente (params) y cómo se entrena
    (training). Lo del experimento manda sobre lo general del fichero.
    """
    training = {**config['entrenamiento'], **{k: v for k, v in experiment.items() if k in TRAINING_KEYS}}
    params = {**config['hiperparametros'],
              **{k: v for k, v in experiment.items() if k not in TRAINING_KEYS and k != 'exp_name'}}
    # epsilon_min_episode (episodio en el que epsilon llega al mínimo) es más fácil de leer que el
    # porcentaje de episodios que usa el agente (epsilon_percentage, como en la práctica)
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
        # lo que cambia en este experimento (se guarda en el .json para reconocerlo en las tablas)
        changes = {k: v for k, v in experiment.items() if k not in TRAINING_KEYS and k != 'exp_name'}
        for seed in training['semillas']:
            jobs.append((experiment['exp_name'], {**params, 'seed': seed}, training['total_episodes'],
                         {**changes, 'seed': seed}))
    return jobs


def make_environments(params):
    """
    Los dos entornos de un entrenamiento: uno para entrenar y otro para los tests (ver DQNAgent.__init__).
      - env_config (opcional): cambios en la configuración del entorno, p. ej. los pesos de la recompensa
        (reward shaping). Solo en el de ENTRENAMIENTO: el de test se queda con la recompensa original,
        para que los tests de todos los experimentos midan lo mismo y sean comparables.
      - see_behind y vehicles_count (opcionales): la observación (ver observation_settings). En LOS DOS:
        la red tiene que ver lo mismo al entrenar y en el test.
      - lane_change_penalty y crash_penalty (opcionales, 0 = nada): wrappers, solo al entrenar.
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
    # algoritmo: 'dqn' (agents/dqn.py), 'ppo' (agents/ppo.py) o 'qlearning' (agents/qlearning.py)
    agent = AGENTS[params.get('agent', 'dqn')](environment=environment, params=params,
                                                test_environment=test_environment)
    # copias intermedias del modelo (si checkpoint_every > 0), en results/models/checkpoints/, con la hora
    # de INICIO del entrenamiento: el nombre final (run_name) se decide al acabar
    file_name = f"{exp_name.replace(' ', '_')}_s{params['seed']}"
    start_string = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results = agent.train(total_episodes=total_episodes,
                          checkpoint_prefix=f"results/models/checkpoints/{start_string}_{file_name}")

    # test final: 100 episodios con las semillas 0-99, los mismos que los baselines
    test_results = agent.test(total_episodes=100, print_info=False)
    print()
    print_summary(params.get('agent', 'dqn').upper(), test_results)
    baselines = load_baselines()
    for name, baseline_results in baselines.items():
        print_summary(name, baseline_results)

    # todo se guarda con la fecha y hora como nombre, como Results.save de la práctica, más el experimento
    # y la semilla (si dos entrenamientos acaban en el mismo segundo, así no se sobrescriben)
    time_string = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{time_string}_{file_name}"
    model_extension = getattr(agent, 'model_extension', '.pt')   # redes: .pt; tabla de Q-learning: .pkl
    agent.save_model(filename=f"results/models/{run_name}{model_extension}")
    results['experiment_name'] = f"{exp_name} {changes}"
    results['exp_name'] = exp_name
    results['time_string'] = time_string
    results['params'] = changes                         # lo que cambia en este experimento
    results['hyperparameters'] = agent.get_params()     # todos, también los que van por defecto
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
    # cada proceso usa un solo núcleo: así varios entrenamientos a la vez no se quitan la CPU entre ellos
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
    # por defecto, 6 a la vez: el portátil tiene 8 núcleos y se dejan 2 libres (caben hasta 12 en 16 GB de RAM)
    processes = processes or min(len(jobs), 6)
    print(f"{name}: {len(jobs)} entrenamientos, {processes} a la vez. "
          f"El detalle de cada uno, en results/logs/")
    if processes == 1:
        # uno detrás de otro, en este mismo proceso y con la salida por pantalla
        for exp_name, params, total_episodes, changes in jobs:
            train_one(exp_name, params, total_episodes, changes)
        return
    with multiprocessing.Pool(processes) as pool:
        # imap_unordered: va devolviendo cada entrenamiento según termina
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

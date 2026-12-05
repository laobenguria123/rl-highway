"""
    Entrena un agente DQN en highway-fast-v0, como lunar_lander_train.py de la práctica.
    Al terminar:
      1. guarda el modelo y los resultados (results/models y results/train),
      2. hace un test final de 100 episodios y lo compara con los baselines,
      3. dibuja la figura de la práctica (figuras 2 y 3 de qlearning_II.pdf, pág. 8):
         recompensa de entrenamiento filtrada, epsilon y test inline, y además los choques.
"""
import datetime
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import highway_env  # registra los entornos de highway en gymnasium
from agents.dqn import DQNAgent
from highway_baselines import print_summary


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
    axes[1].plot(train['episode'], train['epsilon'], color='tab:orange')
    axes[1].set_ylabel('epsilon')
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


def observation_settings(see_behind=False):
    """
    Configuración de la observación para gym.make. Con see_behind=False devuelve {}: el entorno queda
    exactamente como siempre. Con True hay que dar el diccionario 'observation' entero, porque configure()
    lo sustituye, no lo mezcla (abstract.py, línea 129); por defecto solo lleva {'type': 'Kinematics'}
    (abstract.py, línea 110), así que no se pierde nada. También lo usa highway_test.py.
    """
    if not see_behind:
        return {}
    return {'observation': {'type': 'Kinematics', 'see_behind': True}}


def train_dqn(params={'seed': 0}, total_episodes_train=1000, exp_name='DQN oficial', show_plot=True):
    # hiperparámetros: los valores por defecto de DQNAgent, que desde el 2026-12-01 son los del ejemplo
    # oficial de HighwayEnv (hasta entonces, los de la práctica de LunarLander, con 500 episodios).
    # En params solo se escribe lo que se cambia; la idea es cambiar uno cada vez y anotarlo en RESULTADOS.md
    # exp_name: nombre corto del experimento (lo usa highway_train_multi.py para agrupar las semillas)
    experiment_name = exp_name + ' ' + str(params)

    # dos entornos: uno para entrenar y otro para los tests (ver DQNAgent.__init__)
    # env_config (opcional): cambios en la configuración del entorno, p. ej. los pesos de la recompensa
    # (reward shaping). Solo se aplican al entorno de ENTRENAMIENTO: el de test se queda con la
    # recompensa original, para que los tests de todos los experimentos midan lo mismo y sean comparables
    env_config = params.get('env_config', {})
    # see_behind (opcional, False por defecto, como la librería): que la observación incluya los coches de
    # detrás. Con False solo entra uno de detrás si está a menos de 10 m (road.py, línea 435). A diferencia
    # de lo anterior, se aplica a LOS DOS entornos: la red tiene que ver lo mismo al entrenar y en el test
    observation_config = observation_settings(params.get('see_behind', False))
    environment = gym.make("highway-fast-v0", config={**env_config, **observation_config})
    # penalización por cambiar de carril (opcional, 0 = sin penalización): también solo al entrenar
    if params.get('lane_change_penalty', 0):
        environment = LaneChangePenalty(environment, params['lane_change_penalty'])
    # castigo extra al chocar (opcional, 0 = sin castigo): también solo al entrenar
    if params.get('crash_penalty', 0):
        environment = CrashPenalty(environment, params['crash_penalty'])
    test_environment = gym.make("highway-fast-v0", config=observation_config)
    agent = DQNAgent(environment=environment, params=params, test_environment=test_environment)
    # copias intermedias del modelo (solo si params lleva 'checkpoint_every'), en results/models/checkpoints/
    # con la hora de INICIO del entrenamiento: el nombre final (run_name) se decide al acabar
    start_string = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_prefix = f"results/models/checkpoints/{start_string}_{exp_name.replace(' ', '_')}_s{params.get('seed', 0)}"
    results = agent.train(total_episodes=total_episodes_train, checkpoint_prefix=checkpoint_prefix)

    # test final: 100 episodios con las semillas 0-99, los mismos que los baselines
    test_results = agent.test(total_episodes=100, print_info=False)
    print()
    print_summary('DQN', test_results)
    baselines = load_baselines()
    for name, baseline_results in baselines.items():
        print_summary(name, baseline_results)

    # guardar todo con la fecha y hora del entrenamiento como nombre, como Results.save de la práctica.
    # Se añaden el experimento y la semilla: si varios entrenamientos en paralelo acaban en el mismo
    # segundo, así no se sobrescriben entre ellos
    time_string = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{time_string}_{exp_name.replace(' ', '_')}_s{params.get('seed', 0)}"
    agent.save_model(filename=f"results/models/{run_name}.pt")
    results['experiment_name'] = experiment_name
    results['exp_name'] = exp_name
    results['time_string'] = time_string
    results['params'] = params                          # solo lo que se ha cambiado
    results['hyperparameters'] = agent.get_params()     # todos, también los que van por defecto
    results['total_episodes'] = total_episodes_train
    results['test'] = test_results
    os.makedirs("results/train", exist_ok=True)
    with open(f"results/train/{run_name}.json", "w") as f:
        json.dump(results, f)
    print(f"Guardado: results/models/{run_name}.pt y results/train/{run_name}.json")

    plot_results(results, baselines, filename=f"results/train/{run_name}.png", show=show_plot)
    environment.close()
    test_environment.close()


if __name__ == "__main__":
    train_dqn()

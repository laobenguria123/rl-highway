"""
    Baselines (agentes de referencia) para highway-fast-v0.
    No aprenden nada: sirven para saber qué resultado se obtiene "gratis"
    y poder compararlo después con DQN.
      - aleatorio: elige una de las 5 acciones al azar
      - fijo: siempre IDLE (mantener carril y velocidad)
      - humano: conduces tú con el teclado, como el ejercicio 5.1 de la práctica de Q-learning II
        [ARRIBA] carril izquierdo  [ABAJO] carril derecho  [DERECHA] acelerar  [IZQUIERDA] frenar
    El número de episodios va en configs/metodos.yml (sección baselines).
        python highway_baselines.py            -> aleatorio y fijo (results/baselines/)
        python highway_baselines.py --humano   -> baseline humano (abre una ventana)
"""
import argparse
import json
import os
import time
import yaml
import numpy as np
import gymnasium as gym
import highway_env  # registra los entornos de highway en gymnasium

# acciones: 0 LANE_LEFT, 1 IDLE, 2 LANE_RIGHT, 3 FASTER, 4 SLOWER
IDLE = 1


def random_policy(environment, state):
    return environment.action_space.sample()


def fixed_policy(environment, state):
    return IDLE


def evaluate(environment, policy, total_episodes):
    """
    Ejecuta total_episodes episodios con la política dada y guarda, por episodio:
    retorno, pasos, si ha chocado y velocidad media.
    El episodio i usa la semilla i: todas las políticas se enfrentan al mismo tráfico.
    """
    results = {'total_reward': [], 'steps': [], 'crashed': [], 'mean_speed': []}
    for episode in range(total_episodes):
        state, info = environment.reset(seed=episode)
        total_reward = 0
        speeds = []
        while True:
            action = policy(environment, state)
            state, reward, terminated, truncated, info = environment.step(action)
            total_reward += reward
            speeds.append(info['speed'])
            if terminated or truncated:
                break
        results['total_reward'].append(total_reward)
        results['steps'].append(len(speeds))
        results['crashed'].append(bool(info['crashed']))
        results['mean_speed'].append(float(np.mean(speeds)))
    return results


def print_summary(name, results):
    print(f"{name:10s} | retorno: {np.mean(results['total_reward']):5.2f} ± {np.std(results['total_reward']):4.2f}"
          f" | choques: {100 * np.mean(results['crashed']):3.0f} %"
          f" | pasos: {np.mean(results['steps']):4.1f}"
          f" | velocidad: {np.mean(results['mean_speed']):4.1f} m/s")


def save(name, results):
    os.makedirs("results/baselines", exist_ok=True)
    with open(f"results/baselines/{name}.json", "w") as f:
        json.dump(results, f)


def run_baselines(total_episodes=100):
    environment = gym.make("highway-fast-v0")
    environment.action_space.seed(0)  # para que el agente aleatorio sea reproducible
    policies = {'aleatorio': random_policy,
                'fijo': fixed_policy}
    for name, policy in policies.items():
        results = evaluate(environment, policy, total_episodes)
        print_summary(name, results)
        save(name, results)
    environment.close()


def test_human(total_episodes=20):
    # manual_control: el coche obedece al teclado (se ignora la acción que se pasa a step)
    # real_time_rendering: 1 paso = 1 segundo real, para que dé tiempo a reaccionar
    environment = gym.make("highway-fast-v0", render_mode="human",
                           config={"manual_control": True,
                                   "real_time_rendering": True,
                                   "simulation_frequency": 15})
    results = {'total_reward': [], 'steps': [], 'crashed': [], 'mean_speed': []}
    print("Controles: [ARRIBA] carril izq. | [ABAJO] carril dcho. | [DERECHA]    acelerar | [IZQUIERDA] frenar")
    for episode in range(total_episodes):
        # misma semilla que los baselines: el mismo tráfico que en sus primeros episodios
        state, info = environment.reset(seed=episode)
        environment.render()
        print(f"Episodio {episode}: ¡preparado!")
        time.sleep(2)  # dos segundos para prepararse antes de arrancar
        total_reward = 0
        speeds = []
        while True:
            # la acción que se pasa no se usa: manda el teclado
            state, reward, terminated, truncated, info = environment.step(IDLE)
            total_reward += reward
            speeds.append(info['speed'])
            if terminated or truncated:
                break
        results['total_reward'].append(total_reward)
        results['steps'].append(len(speeds))
        results['crashed'].append(bool(info['crashed']))
        results['mean_speed'].append(sum(speeds) / len(speeds))
        print(f"Episodio {episode:2d} | pasos: {len(speeds):2d} | retorno: {total_reward:5.2f} | choque: {info['crashed']}")
    environment.close()
    print_summary('humano', results)
    save('humano', results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baselines: aleatorio y fijo, o humano con el teclado")
    parser.add_argument('--humano', action='store_true', help="conducir tú (abre una ventana)")
    args = parser.parse_args()
    with open("configs/metodos.yml", encoding='utf-8') as f:
        config = yaml.safe_load(f)['baselines']
    if args.humano:
        test_human(config['humano']['episodios'])
    else:
        run_baselines(config['episodios'])

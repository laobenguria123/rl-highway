"""
    Baselines para highway-fast-v0: no aprenden, sirven para saber qué resultado se obtiene "gratis".
      - aleatorio: una de las 5 acciones al azar
      - fijo: siempre IDLE (mantener carril y velocidad)
    Episodios: configs/metodos.yml, sección baselines. Guarda en results/baselines/.
        python highway_baselines.py
"""
import json
import os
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


if __name__ == "__main__":
    with open("configs/metodos.yml", encoding='utf-8') as f:
        config = yaml.safe_load(f)['baselines']
    run_baselines(config['episodios'])

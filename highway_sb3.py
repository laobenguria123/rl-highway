"""
    DQN de Stable-Baselines3 con la configuración oficial de HighwayEnv, para comparar con agents/dqn.py.
    Configuración: configs/metodos.yml, sección sb3_dqn (sacada de scripts/sb3_highway_dqn.py de HighwayEnv).
        python highway_sb3.py
    Mismo test que los demás agentes: semillas 0-99, política voraz y recompensa original.
"""
import os
import sys
import json
import datetime
from multiprocessing import Pool
import numpy as np
import yaml
import torch
import gymnasium as gym
import highway_env  # registra los entornos de highway en gymnasium
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from highway_baselines import print_summary


class EpisodeLogger(BaseCallback):
    """Guarda cada episodio de entrenamiento y para al llegar a total_episodes (SB3 cuenta pasos, no episodios)."""
    def __init__(self, total_episodes):
        super().__init__()
        self.total_episodes = total_episodes
        self.results = {'episode': [], 'total_reward': [], 'steps': [], 'crashed': [], 'mean_speed': []}
        self.reward, self.speeds = 0.0, []

    def _on_step(self):
        info = self.locals['infos'][0]
        self.reward += float(self.locals['rewards'][0])
        self.speeds.append(info['speed'])
        if self.locals['dones'][0]:
            r = self.results
            r['episode'].append(len(r['episode']))
            r['total_reward'].append(self.reward)
            r['steps'].append(len(self.speeds))
            r['crashed'].append(bool(info['crashed']))
            r['mean_speed'].append(float(np.mean(self.speeds)))
            self.reward, self.speeds = 0.0, []
            if len(r['episode']) % 1000 == 0:
                last = slice(-1000, None)
                print(f"s{self.model.seed} ep {len(r['episode'])}: últimos 1000 -> ret "
                      f"{np.mean(r['total_reward'][last]):.2f}, choques {100 * np.mean(r['crashed'][last]):.1f} %,"
                      f" vel {np.mean(r['mean_speed'][last]):.1f}, pasos {self.num_timesteps}", flush=True)
            return len(r['episode']) < self.total_episodes   # False = parar el entrenamiento
        return True


def test_sb3(model, total_episodes=100):
    """Como DQNAgent.test: un episodio por semilla (0, 1, 2...), política voraz."""
    environment = gym.make("highway-fast-v0")
    results = {'total_reward': [], 'steps': [], 'crashed': [], 'mean_speed': []}
    actions = np.zeros(5, dtype=int)  # 0 LANE_LEFT, 1 IDLE, 2 LANE_RIGHT, 3 FASTER, 4 SLOWER
    for episode in range(total_episodes):
        state, _ = environment.reset(seed=episode)
        total_reward, steps, speeds = 0.0, 0, []
        while True:
            action, _ = model.predict(state, deterministic=True)
            action = int(action)
            actions[action] += 1
            state, reward, terminated, truncated, info = environment.step(action)
            total_reward += reward
            steps += 1
            speeds.append(info['speed'])
            if terminated or truncated:
                break
        results['total_reward'].append(total_reward)
        results['steps'].append(steps)
        results['crashed'].append(bool(info['crashed']))
        results['mean_speed'].append(float(np.mean(speeds)))
    environment.close()
    results['action_counts'] = actions.tolist()
    return results


def train_and_test(job):
    config, seed = job
    if 'hilos_torch' in config:
        torch.set_num_threads(config['hilos_torch'])
    start = datetime.datetime.now()
    # tráfico de entrenamiento con semillas distintas de las del test (0-99)
    env = make_vec_env("highway-fast-v0", n_envs=config['n_envs'],
                       seed=config['semilla_entorno'] + config['paso_semilla'] * seed)
    model = DQN("MlpPolicy", env, seed=seed, verbose=0, **config['hiperparametros'])
    logger = EpisodeLogger(config['total_episodes'])
    model.learn(total_timesteps=config['max_timesteps'], callback=logger, progress_bar=False)
    env.close()
    minutes = (datetime.datetime.now() - start).total_seconds() / 60
    test_results = test_sb3(model)
    exp_name = config['exp_name']
    print_summary(f'{exp_name} s{seed}', test_results)

    time_string = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{time_string}_{exp_name.replace(' ', '_')}_s{seed}"
    os.makedirs("results/models", exist_ok=True)
    os.makedirs("results/train", exist_ok=True)
    model.save(f"results/models/{run_name}")  # SB3 añade .zip
    results = {'exp_name': exp_name, 'time_string': time_string, 'seed': seed, 'train_minutes': minutes,
               'total_timesteps': int(sum(logger.results['steps'])),
               'hyperparameters': {'n_envs': config['n_envs'], **config['hiperparametros']},
               'test': test_results, 'total_episodes': config['total_episodes'], 'train': logger.results}
    with open(f"results/train/{run_name}.json", "w") as f:
        json.dump(results, f)
    print(f"Guardado: results/models/{run_name}.zip y results/train/{run_name}.json ({minutes:.1f} min)", flush=True)


if __name__ == "__main__":
    # en Windows, todo lo que lanza procesos tiene que ir dentro de este if
    sys.stdout.reconfigure(encoding='utf-8')
    with open("configs/metodos.yml", encoding='utf-8') as f:
        config = yaml.safe_load(f)['sb3_dqn']
    jobs = [(config, seed) for seed in config['semillas']]
    if config.get('procesos', 1) == 1:
        for job in jobs:
            train_and_test(job)
    else:
        with Pool(config['procesos']) as pool:
            pool.map(train_and_test, jobs)

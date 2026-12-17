"""
    Ver conducir a un modelo entrenado, como lunar_lander_test.py de la práctica (ejercicio 5.5).
      python highway_test.py                      -> lista los modelos finales y pregunta cuál
      python highway_test.py Dueling_DQN_10000ep  -> los que contienen ese texto (también las copias)
      python highway_test.py <archivo>.pt -n 20   -> ese modelo, 20 episodios
      python highway_test.py ... --sin-ventana    -> sin ventana, mucho más rápido
"""
import argparse
import glob
import os
import gymnasium as gym
import pygame
import highway_env  # registra los entornos de highway en gymnasium
import torch
from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from highway_baselines import print_summary
from highway_train import observation_settings


def choose_model(text=''):
    """El archivo del modelo: text si es un archivo, y si no, los modelos que lo contienen (pregunta cuál)."""
    if text and os.path.isfile(text):
        return text
    models = sorted(glob.glob("results/models/*.pt"))
    if text:
        # con texto, también las copias intermedias
        models += sorted(glob.glob("results/models/checkpoints/*.pt"))
        models = [m for m in models if text.lower() in os.path.basename(m).lower()]
    if not models:
        raise FileNotFoundError(f"No hay ningún modelo en results/models que contenga '{text}'")
    if len(models) == 1:
        return models[0]
    for i, model in enumerate(models):
        print(f"{i:3d}  {os.path.basename(model)}")
    choice = input("Número del modelo (Enter = el último de la lista): ").strip()
    return models[int(choice)] if choice else models[-1]


class RenderSpeed(gym.Wrapper):
    """Dibuja la ventana `speed` veces más rápido. La simulación no cambia, solo se ve más deprisa."""
    def __init__(self, env, speed):
        super().__init__(env)
        self.speed = speed

    def tick(self, fps):
        return self.clock.tick(fps * self.speed)

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        viewer = self.env.unwrapped.viewer  # la ventana se crea en el primer reset
        if viewer is not None and viewer.clock is not self:
            self.clock = pygame.time.Clock()
            viewer.clock = self  # la ventana llamará a self.tick(fps)
        return result


def test_dqn(model_filename, total_episodes=15, render=True, speed=2, first_seed=0, see_behind=False,
             vehicles_count=None):
    # vehicles_count=None: se deduce de la primera capa de la red (5 datos por coche)
    if vehicles_count is None:
        weights = torch.load(model_filename)
        first_layer = [v for k, v in weights.items() if k.endswith('_net') and isinstance(v, dict)][0]
        vehicles_count = list(first_layer.values())[0].shape[1] // 5
    environment = gym.make("highway-fast-v0", render_mode="human" if render else None,
                           config={"real_time_rendering": True, **observation_settings(see_behind, vehicles_count)})
    if render:
        environment = RenderSpeed(environment, speed)
    is_ppo = torch.load(model_filename).get('algorithm') == 'ppo'
    agent = PPOAgent(environment=environment) if is_ppo else DQNAgent(environment=environment)
    agent.read_model(filename=model_filename)
    model_name = os.path.basename(model_filename)
    print(f"Modelo: {model_name} | red {agent.hidden_layer_sizes} | {'PPO' if is_ppo else ('Dueling' if agent.dueling else 'red Q normal')}"
          f" | {'ve detrás' if see_behind else 'solo 10 m hacia atrás'} | {vehicles_count} coches (con el suyo)")
    # first_seed = 0: el tráfico del test final; otro valor (p. ej. 500): tráfico nuevo
    results = agent.test(total_episodes=total_episodes, first_seed=first_seed)
    print_summary(model_name, results)
    environment.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ver conducir a un agente entrenado")
    parser.add_argument('model', nargs='?', default='', help="archivo .pt o parte de su nombre")
    parser.add_argument('-n', '--episodes', type=int, default=5, help="número de episodios (por defecto 5)")
    parser.add_argument('--sin-ventana', action='store_true', help="sin ventana: más rápido, para medir")
    parser.add_argument('-v', '--velocidad', type=float, default=2,
                        help="velocidad de la ventana: 1 = real, 2 = el doble (por defecto 2)")
    parser.add_argument('-s', '--semilla', type=int, default=0,
                        help="semilla del primer episodio: el tráfico que se ve (por defecto 0)")
    parser.add_argument('--ver-detras', action='store_true',
                        help="observación con see_behind=True (para los modelos entrenados así)")
    args = parser.parse_args()
    model_filename = choose_model(args.model)
    # los modelos entrenados viendo detrás llevan 've_detras' en el nombre
    see_behind = args.ver_detras or 've_detras' in os.path.basename(model_filename).lower()
    test_dqn(model_filename, total_episodes=args.episodes, render=not args.sin_ventana,
             speed=args.velocidad, first_seed=args.semilla, see_behind=see_behind)

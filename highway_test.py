"""
    Carga un modelo entrenado con highway_train.py y lo vemos conducir en una ventana
    (render_mode="human"), como lunar_lander_test.py de la práctica (ejercicio 5.5).
    Se elige el modelo a mano:
      python highway_test.py                      -> lista los modelos finales y pregunta cuál
      python highway_test.py Dueling_DQN_10000ep  -> solo los que contienen ese texto (también las copias
                                                     intermedias de results/models/checkpoints)
      python highway_test.py results/models/<archivo>.pt -n 20 -> ese modelo, 20 episodios
      python highway_test.py ... --sin-ventana    -> sin ventana, mucho más rápido (para 100 episodios)
      python highway_test.py ... --ver-detras     -> observación con see_behind=True (automático si el
                                                     nombre del modelo lleva 've_detras')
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
    """
    Devuelve el archivo del modelo a probar. Si text es un archivo que existe, ese. Si no, busca los
    modelos cuyo nombre contiene text (sin distinguir mayúsculas); si hay uno, ese, y si hay varios,
    los enseña numerados y pregunta cuál. Sin text, se ofrecen solo los modelos finales.
    """
    if text and os.path.isfile(text):
        return text
    models = sorted(glob.glob("results/models/*.pt"))
    if text:
        # con un texto también se buscan las copias intermedias (p. ej. 'Dueling_DQN_10000ep_s1_ep5000')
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
    """
    Solo para ver la ventana: la dibuja `speed` veces más rápido que la velocidad real.
    Con real_time_rendering=True, HighwayEnv espera entre fotogramas con un reloj de pygame
    (clock.tick(simulation_frequency), graphics.py, línea 160). Aquí se cambia ese reloj por uno que
    pide `speed` veces más fotogramas por segundo. La física del simulador no cambia: el agente
    ve exactamente lo mismo que al entrenar, solo se ve más deprisa.
    """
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
    # con render=True se abre la ventana; con render=False va mucho más rápido (para muchos episodios)
    # speed: 1 = velocidad real (30 s por episodio), 2 = el doble de rápido, etc.
    # see_behind y vehicles_count: la misma observación con la que se entrenó el modelo (ver observation_settings).
    # vehicles_count=None: se deduce del tamaño de la primera capa de la red (5 datos por coche)
    if vehicles_count is None:
        weights = torch.load(model_filename)
        first_layer = [v for k, v in weights.items() if k.endswith('_net') and isinstance(v, dict)][0]
        vehicles_count = list(first_layer.values())[0].shape[1] // 5
    environment = gym.make("highway-fast-v0", render_mode="human" if render else None,
                           config={"real_time_rendering": True, **observation_settings(see_behind, vehicles_count)})
    if render:
        environment = RenderSpeed(environment, speed)
    # los modelos de PPO guardan 'algorithm': 'ppo' (los de DQN no guardan la clave)
    is_ppo = torch.load(model_filename).get('algorithm') == 'ppo'
    agent = PPOAgent(environment=environment) if is_ppo else DQNAgent(environment=environment)
    agent.read_model(filename=model_filename)
    model_name = os.path.basename(model_filename)
    print(f"Modelo: {model_name} | red {agent.hidden_layer_sizes} | {'PPO' if is_ppo else ('Dueling' if agent.dueling else 'red Q normal')}"
          f" | {'ve detrás' if see_behind else 'solo 10 m hacia atrás'} | {vehicles_count} coches (con el suyo)")
    # el episodio i usa la semilla first_seed + i. Con first_seed = 0, los primeros episodios son el mismo
    # tráfico que el test final; con otro valor (p. ej. 500), tráfico que el agente no se ha examinado nunca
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
    # los modelos entrenados viendo detrás llevan 've_detras' en el nombre: se activa solo, para no
    # probarlos por descuido con una observación distinta de la que aprendieron
    see_behind = args.ver_detras or 've_detras' in os.path.basename(model_filename).lower()
    test_dqn(model_filename, total_episodes=args.episodes, render=not args.sin_ventana,
             speed=args.velocidad, first_seed=args.semilla, see_behind=see_behind)

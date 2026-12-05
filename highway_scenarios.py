"""
Entorno multiescenario para entrenar un agente general (aprendizaje multitarea, ampliación del trabajo).
En cada reset se elige al azar uno de los escenarios y se juega el episodio entero en él.
A la observación (5x5) se le añade una fila con el indicador del escenario: [1, 0, 0, 0, 0] = highway,
[0, 1, 0, 0, 0] = merge, [0, 0, 1, 0, 0] = roundabout. Sin ella, la red no sabría que en la rotonda
"FASTER" lleva a 8 o 16 m/s y en la autopista a 25 o 30 (velocidades objetivo distintas).
El agente (DQNAgent) no cambia: para él es un entorno más, con observaciones de 6x5.
"""
import numpy as np
import gymnasium as gym
import highway_env  # registra los entornos de highway en gymnasium

# todos los escenarios, en un orden fijo: la posición es la del 1 en el indicador
# (roundabout se configura con la observación de highway: la suya usa coordenadas absolutas,
#  roundabout_env.py, líneas 19-25, y la red tiene que ver lo mismo en todos los escenarios)
SCENARIOS = {'highway': ('highway-fast-v0', {}),
             'merge': ('merge-v0', {}),
             'roundabout': ('roundabout-v0', {'observation': {'type': 'Kinematics'}})}
ALL_NAMES = list(SCENARIOS)


class MultiScenarioEnv(gym.Env):
    def __init__(self, scenarios=('highway', 'merge', 'roundabout')):
        self.names = list(scenarios)
        self.envs = [gym.make(SCENARIOS[name][0], config=SCENARIOS[name][1]) for name in self.names]
        # las 5 acciones son las mismas en los tres (LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER)
        self.action_space = self.envs[0].action_space
        rows, columns = self.envs[0].observation_space.shape          # (5, 5)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(rows + 1, columns), dtype=np.float32)
        self.current = 0      # índice (en self.names) del escenario del episodio actual

    def add_indicator(self, obs):
        """Añade la fila del indicador: un 1 en la posición del escenario (en ALL_NAMES)."""
        indicator = np.zeros(obs.shape[1], dtype=np.float32)
        indicator[ALL_NAMES.index(self.names[self.current])] = 1.0
        return np.vstack([obs, indicator]).astype(np.float32)

    def reset(self, seed=None, options=None):
        # super().reset(seed) siembra self.np_random, el generador con el que se elige el escenario:
        # con la misma semilla, el mismo escenario (los tests salen siempre iguales)
        super().reset(seed=seed)
        self.current = int(self.np_random.integers(len(self.envs)))
        if seed is not None:
            # se siembran TODOS los escenarios, no solo el elegido: si no, el primer episodio de los
            # otros tendría tráfico al azar y el entrenamiento no sería reproducible
            results = [env.reset(seed=seed) for env in self.envs]
            obs, info = results[self.current]
        else:
            obs, info = self.envs[self.current].reset()
        info['scenario'] = self.names[self.current]
        return self.add_indicator(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.envs[self.current].step(action)
        info['scenario'] = self.names[self.current]
        return self.add_indicator(obs), reward, terminated, truncated, info

    def close(self):
        for env in self.envs:
            env.close()

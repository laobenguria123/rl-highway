"""
    Q-learning tabular con el estado discretizado, para highway-fast-v0, como el apartado 4 de la
    práctica de Q-learning II (qlearning_discrete.py). Es el baseline del DQN: mismos tests, sin red.

    Discretizar los 25 números de la observación uno a uno daría una tabla enorme (con 3 cortes,
    4^25 ≈ 10^15 estados). Por eso se resume en 8 variables (ver discretize_state): 3·3·6·8·8 = 3456
    combinaciones, de las que solo 864 pueden darse; al entrenar se visitan unas 610.
"""
import os
import pickle
from collections import defaultdict
import numpy as np
from tqdm import tqdm

# rangos con los que la librería normaliza la observación a [-1, 1], para pasar a metros y m/s
X_RANGE = 5.0 * 40       # x: [-200, 200] m (5 * velocidad máxima)
Y_RANGE = 4.0 * 3        # y: [-12, 12] m (ancho de carril 4 m * 3 carriles)
V_RANGE = 2.0 * 40       # vx, vy: [-80, 80] m/s
LANE_WIDTH = 4.0

# cortes de la discretización (como X_BINS, Y_BINS... en la práctica)
SPEED_BINS = np.array([22.5, 27.5])     # velocidad del agente: ~20 / ~25 / ~30 m/s
GAP_BINS = np.array([15.0, 35.0])       # distancia al coche de delante: < 15 m / 15-35 m / > 35 m o ninguno
NO_LANE = 3                             # código para "no hay carril" a ese lado


class QLearningAgent:
    """Q-learning con discretización. Mismos métodos que DQNAgent, para usarlo desde los mismos scripts."""
    model_extension = '.pkl'   # la tabla se guarda con pickle, como en la práctica

    def __init__(self, environment, params={}, test_environment=None):
        self.env = environment
        # entorno aparte para los tests, como en DQNAgent
        self.test_env = test_environment if test_environment is not None else environment
        self.action_size = self.env.action_space.n
        # hiperparámetros
        self.alpha = params.get('alpha', 0.1)       # tasa de aprendizaje de la tabla
        self.gamma = params.get('gamma', 0.8)
        # inicialización optimista: el retorno máximo, 1 / (1 - gamma) = 5. Con ceros, como las recompensas
        # son positivas, la primera acción probada ya parecería la mejor y no se probarían las demás
        self.q_init = params.get('q_init', 1.0 / (1.0 - self.gamma))
        # la tabla es un diccionario: un estado nuevo se crea con q_init en todas las acciones
        self.q_table = defaultdict(self.new_row)
        self.epsilon_max = params.get('epsilon_max', 1.0)
        self.epsilon_min = params.get('epsilon_min', 0.01)
        self.epsilon_percentage = params.get('epsilon_percentage', 0.25)
        self.training_tests = params.get('training_tests', (50, 10))
        self.checkpoint_every = params.get('checkpoint_every', 0)
        self.seed = params.get('seed', 0)
        self.rng = np.random.default_rng(self.seed)

    def new_row(self):
        """Fila de la tabla para un estado nuevo: q_init en todas las acciones."""
        return np.full(self.action_size, self.q_init)

    def get_params(self):
        return {'algorithm': 'qlearning', 'alpha': self.alpha, 'gamma': self.gamma, 'q_init': self.q_init,
                'epsilon_max': self.epsilon_max, 'epsilon_min': self.epsilon_min,
                'epsilon_percentage': self.epsilon_percentage, 'training_tests': list(self.training_tests),
                'seed': self.seed, 'checkpoint_every': self.checkpoint_every}

    def epsilon(self, episode, total_episodes):
        """Decaimiento geométrico, igual que en DQNAgent (EpsilonGreedyGeom de la práctica)."""
        target_episodes = self.epsilon_percentage * total_episodes
        decay = (self.epsilon_min / self.epsilon_max) ** (1.0 / target_episodes)
        return max(self.epsilon_min, self.epsilon_max * decay ** episode)

    def discretize_state(self, state):
        """
        Convierte la observación (5 x 5, normalizada) en una tupla de enteros:
          (carril del agente, velocidad del agente,
           hueco delante en su carril, si el de delante se acerca (va más lento),
           hueco delante en el carril de la izquierda, si hay un coche al lado/detrás a la izquierda,
           hueco delante en el carril de la derecha, si hay un coche al lado/detrás a la derecha)
        Fila 0: el agente (y, vx absolutas). Filas 1-4: los otros coches, relativos al agente.
        """
        ego = state[0]
        ego_lane = int(np.clip(np.round(ego[2] * Y_RANGE / LANE_WIDTH), 0, 2))   # 0 = izquierda, 2 = derecha
        ego_speed = int(np.digitize(ego[3] * V_RANGE, SPEED_BINS))
        # coches observados: posición y velocidad relativas en metros y m/s
        others = [(v[1] * X_RANGE, v[2] * Y_RANGE, v[3] * V_RANGE) for v in state[1:] if v[0] > 0.5]

        def lane_info(side):
            """side = -1 (izquierda), 0 (su carril), +1 (derecha)."""
            if not 0 <= ego_lane + side <= 2:
                return NO_LANE, 0, 0
            in_lane = [(dx, dvx) for dx, dy, dvx in others if abs(dy - side * LANE_WIDTH) < LANE_WIDTH / 2]
            ahead = [(dx, dvx) for dx, dvx in in_lane if dx > 0]
            # coche al lado o detrás
            beside = int(any(dx <= 5.0 for dx, dvx in in_lane))
            if not ahead:
                return 2, beside, 0
            gap, dvx = min(ahead)
            # hueco: 0 < 15 m, 1 de 15 a 35 m, 2 > 35 m
            return int(np.digitize(gap, GAP_BINS)), beside, int(dvx < 0)

        front_gap, _, closing = lane_info(0)
        left_gap, left_beside, _ = lane_info(-1)
        right_gap, right_beside, _ = lane_info(+1)
        return (ego_lane, ego_speed, front_gap, closing, left_gap, left_beside, right_gap, right_beside)

    def act(self, state_d, epsilon=0.0):
        """Epsilon-greedy sobre la tabla (con epsilon = 0, la política voraz de los tests)."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.action_size))      # explorar
        q_values = self.q_table[state_d]
        # empate (p. ej. estado nuevo): una de las mejores al azar
        best = np.flatnonzero(q_values == q_values.max())
        return int(self.rng.choice(best))                         # explotar

    def update_q_table(self, state_d, action, next_state_d, reward, terminated):
        """
        Ecuación de Bellman, como update_q_table de la práctica:
        Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a)),
        con Q(s',·) = 0 si ha chocado (si se acaba el tiempo, el futuro sigue contando).
        """
        target = reward if terminated else reward + self.gamma * np.max(self.q_table[next_state_d])
        self.q_table[state_d][action] += self.alpha * (target - self.q_table[state_d][action])

    def train(self, total_episodes, checkpoint_prefix=None):
        """Bucle de entrenamiento, con las mismas medidas que DQNAgent.train."""
        train_results = {'episode': [], 'total_reward': [], 'steps': [], 'crashed': [],
                         'mean_speed': [], 'epsilon': [], 'states': []}
        inline_test_results = {'episode': [], 'total_steps': [], 'mean_reward': [], 'std_reward': [],
                               'crash_rate': [], 'mean_steps': [], 'mean_speed': []}
        total_steps = 0
        pbar = tqdm(range(total_episodes), desc='Entrenando Q-learning', colour='green')
        for episode in pbar:
            epsilon = self.epsilon(episode, total_episodes)
            seed = 1000 + self.seed if episode == 0 else None
            state, info = self.env.reset(seed=seed)
            state_d = self.discretize_state(state)
            total_reward = 0
            speeds = []
            while True:
                total_steps += 1
                action = self.act(state_d, epsilon)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                next_state_d = self.discretize_state(next_state)
                self.update_q_table(state_d, action, next_state_d, reward, terminated)
                total_reward += reward
                speeds.append(info['speed'])
                state_d = next_state_d
                if terminated or truncated:
                    break
            train_results['episode'].append(episode)
            train_results['total_reward'].append(float(total_reward))
            train_results['steps'].append(len(speeds))
            train_results['crashed'].append(bool(info['crashed']))
            train_results['mean_speed'].append(float(np.mean(speeds)))
            train_results['epsilon'].append(epsilon)
            train_results['states'].append(len(self.q_table))     # estados visitados
            test_summary = self.inline_test(episode)
            if test_summary is not None:
                test_summary['total_steps'] = total_steps
                for key in inline_test_results:
                    inline_test_results[key].append(test_summary[key])
            if self.checkpoint_every and checkpoint_prefix and (episode + 1) % self.checkpoint_every == 0:
                self.save_model(filename=f"{checkpoint_prefix}_ep{episode + 1}{self.model_extension}")
            pbar.set_postfix(epsilon=f"{epsilon:.2f}", states=len(self.q_table),
                             mean_train_reward=f"{np.mean(train_results['total_reward'][-100:]):.1f}",
                             mean_test_reward=f"{inline_test_results['mean_reward'][-1]:.1f}")
        return {'train': train_results, 'inline_test': inline_test_results}

    def test(self, total_episodes, print_info=True, first_seed=0):
        """Test voraz con las semillas first_seed, first_seed + 1..., como DQNAgent.test."""
        results = {'total_reward': [], 'steps': [], 'crashed': [], 'mean_speed': []}
        for episode in range(first_seed, first_seed + total_episodes):
            state, info = self.test_env.reset(seed=episode)
            total_reward = 0
            speeds = []
            while True:
                # get: el test no añade estados a la tabla. Si hay empate, IDLE si está entre las mejores
                state_d = self.discretize_state(state)
                q_values = self.q_table.get(state_d, self.new_row())
                best = np.flatnonzero(q_values == q_values.max())
                action = 1 if 1 in best else int(best[0])
                state, reward, terminated, truncated, info = self.test_env.step(action)
                total_reward += reward
                speeds.append(info['speed'])
                if terminated or truncated:
                    break
            results['total_reward'].append(float(total_reward))
            results['steps'].append(len(speeds))
            results['crashed'].append(bool(info['crashed']))
            results['mean_speed'].append(float(np.mean(speeds)))
            if print_info:
                print(f"TEST episodio {episode:3d} | pasos: {len(speeds):2d} | retorno: {total_reward:5.2f} | choque: {info['crashed']}")
        return results

    def inline_test(self, episode):
        """Igual que DQNAgent.inline_test."""
        if episode % self.training_tests[0] == 0:
            results = self.test(total_episodes=self.training_tests[1], print_info=False)
            summary = {'episode': episode,
                       'mean_reward': float(np.mean(results['total_reward'])),
                       'std_reward': float(np.std(results['total_reward'])),
                       'crash_rate': float(np.mean(results['crashed'])),
                       'mean_steps': float(np.mean(results['steps'])),
                       'mean_speed': float(np.mean(results['mean_speed']))}
            tqdm.write(f"INLINE TEST episodio {episode:4d} | retorno {summary['mean_reward']:5.1f} ± {summary['std_reward']:4.1f}"
                       f" | choques {100 * summary['crash_rate']:3.0f} % | pasos {summary['mean_steps']:4.1f}"
                       f" | velocidad {summary['mean_speed']:4.1f} m/s | estados {len(self.q_table)}")
            return summary
        return None

    def save_model(self, filename):
        """Guarda la tabla con pickle, como en la práctica."""
        folder = os.path.dirname(filename)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)

    def read_model(self, filename):
        with open(filename, 'rb') as f:
            raw_q_table = pickle.load(f)
        self.q_table = defaultdict(self.new_row, raw_q_table)

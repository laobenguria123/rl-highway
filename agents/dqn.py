"""
    DQN (Deep Q-Network) para highway-fast-v0, con PyTorch.
    Idea (Tema 7): sustituir la tabla Q por una red neuronal que,
    dado un estado, devuelve un Q-valor para cada acción.
"""
import copy
import os
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


class QNetwork(nn.Module):
    """
    Red Q: entra un estado y sale un Q-valor por acción (diseño 2 del Tema 7).
    Por defecto, 25 -> 256 -> 256 -> 5 con ReLU.
    """
    def __init__(self, state_dim, action_dim, hidden_layer_sizes=(256, 256)):
        super().__init__()
        # el estado es una matriz 5x5: Flatten la convierte en un vector de 25
        layers = [nn.Flatten()]
        input_size = state_dim
        for hidden_size in hidden_layer_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size
        # salida sin activación: un Q-valor puede ser cualquier número
        layers.append(nn.Linear(input_size, action_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, state):
        return self.layers(state)


class DuelingQNetwork(nn.Module):
    """
    Red Dueling (Wang et al., 2016): Q(s, a) = V(s) + A(s, a) - media_a A(s, a).
    V(s) es lo que vale el estado y A(s, a) cuánto mejor es cada acción que la media.
    Las capas ocultas son comunes y al final hay una cabeza para V y otra para A.
    """
    def __init__(self, state_dim, action_dim, hidden_layer_sizes=(256, 256)):
        super().__init__()
        layers = [nn.Flatten()]
        input_size = state_dim
        for hidden_size in hidden_layer_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size
        self.trunk = nn.Sequential(*layers)
        self.value_head = nn.Linear(input_size, 1)                # V(s)
        self.advantage_head = nn.Linear(input_size, action_dim)   # A(s, a)

    def forward(self, state):
        features = self.trunk(state)
        value = self.value_head(features)            # (lote, 1)
        advantages = self.advantage_head(features)   # (lote, 5)
        # se resta la media de A para que V y A queden bien definidas
        return value + advantages - advantages.mean(dim=1, keepdim=True)


class ReplayBuffer:
    """
    Memoria de repetición (Tema 7, apartado 5): guarda las últimas `capacity` transiciones
    y devuelve minilotes al azar. Cuando se llena, la nueva sobrescribe a la más antigua.
    """
    def __init__(self, capacity, state_shape):
        self.capacity = capacity
        self.states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.position = 0  # dónde se escribe la siguiente
        self.size = 0      # cuántas hay guardadas

    def store(self, state, action, reward, next_state, done):
        # done solo es True si ha chocado; si se acaba el tiempo no es un final de verdad
        p = self.position
        self.states[p] = state
        self.actions[p] = action
        self.rewards[p] = reward
        self.next_states[p] = next_state
        self.dones[p] = float(done)
        self.position = (p + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = np.random.randint(0, self.size, size=batch_size)
        return (torch.as_tensor(self.states[indices]),
                torch.as_tensor(self.actions[indices]),
                torch.as_tensor(self.rewards[indices]),
                torch.as_tensor(self.next_states[indices]),
                torch.as_tensor(self.dones[indices]))

    def __len__(self):
        return self.size


# Hiperparámetros de la práctica de LunarLander (los primeros que se usaron).
# plot_results_html.py los necesita para los .json más antiguos, que no los guardaban.
PRACTICA_PARAMS = {'gamma': 0.99, 'learning_rate': 0.0005, 'hidden_layer_sizes': (64, 64),
                   'batch_size': 64, 'replay_buffer_size': 50000, 'target_update_freq': 250}


class DQNAgent:
    """
    Agente DQN, siguiendo el apartado 6.2 de la práctica de Q-learning II.
    Los hiperparámetros llegan en params; los que faltan toman el valor por defecto
    (los del ejemplo oficial de HighwayEnv para DQN, con la exploración de la práctica).
    """
    def __init__(self, environment, params={}, test_environment=None):
        self.env = environment
        # entorno aparte para los tests, que usan semillas fijas y siempre la recompensa original
        self.test_env = test_environment if test_environment is not None else environment
        # hiperparámetros
        self.gamma = params.get('gamma', 0.8)
        self.learning_rate = params.get('learning_rate', 0.0005)
        self.hidden_layer_sizes = params.get('hidden_layer_sizes', (256, 256))
        self.batch_size = params.get('batch_size', 32)
        self.replay_buffer_size = params.get('replay_buffer_size', 15000)
        self.target_update_freq = params.get('target_update_freq', 50)  # pasos entre copias Q -> Q^
        self.epsilon_max = params.get('epsilon_max', 1.0)
        self.epsilon_min = params.get('epsilon_min', 0.01)
        self.epsilon_percentage = params.get('epsilon_percentage', 0.25)  # % de episodios hasta epsilon_min
        self.training_tests = params.get('training_tests', (50, 10))  # cada 50 episodios, test de 10
        self.checkpoint_every = params.get('checkpoint_every', 0)     # copia del modelo cada N episodios (0 = no)
        self.seed = params.get('seed', 0)
        self.double_dqn = params.get('double_dqn', False)   # Double DQN (van Hasselt et al., 2016)
        self.dueling = params.get('dueling', False)         # red Dueling (Wang et al., 2016)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        # 6.2.1 Inicialización: red online Q, red target Q^ (copia de Q) y la memoria
        state_shape = self.env.observation_space.shape      # (5, 5)
        state_dim = int(np.prod(state_shape))               # 25
        self.action_dim = self.env.action_space.n           # 5
        network_class = DuelingQNetwork if self.dueling else QNetwork
        self.q_net = network_class(state_dim, self.action_dim, self.hidden_layer_sizes)
        self.target_net = copy.deepcopy(self.q_net)
        self.replay_buffer = ReplayBuffer(self.replay_buffer_size, state_shape)
        # Adam y error cuadrático medio
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.learning_rate)
        self.loss_function = nn.MSELoss()

    def get_params(self):
        """Todos los hiperparámetros del agente, para guardarlos en el .json del entrenamiento."""
        return {'gamma': self.gamma, 'learning_rate': self.learning_rate,
                'hidden_layer_sizes': list(self.hidden_layer_sizes), 'batch_size': self.batch_size,
                'replay_buffer_size': self.replay_buffer_size, 'target_update_freq': self.target_update_freq,
                'epsilon_max': self.epsilon_max, 'epsilon_min': self.epsilon_min,
                'epsilon_percentage': self.epsilon_percentage, 'training_tests': list(self.training_tests),
                'seed': self.seed, 'double_dqn': self.double_dqn, 'dueling': self.dueling,
                'checkpoint_every': self.checkpoint_every}

    def epsilon(self, episode, total_episodes):
        """
        Decaimiento geométrico, como EpsilonGreedyGeom de la práctica: de epsilon_max
        a epsilon_min en el primer epsilon_percentage de los episodios.
        """
        target_episodes = self.epsilon_percentage * total_episodes
        decay = (self.epsilon_min / self.epsilon_max) ** (1.0 / target_episodes)
        return max(self.epsilon_min, self.epsilon_max * decay ** episode)

    @torch.no_grad()
    def act(self, state, epsilon=0.0):
        """6.2.2 Acción epsilon-greedy. Con epsilon=0 es la política voraz de los tests."""
        if np.random.rand() < epsilon:
            return int(np.random.randint(self.action_dim))
        state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)  # dimensión del lote
        q_values = self.q_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def train_networks(self, total_steps):
        """
        Pasos 6.2.4 a 6.2.8 de la práctica (update en el Tema 7). Se llama en cada paso.
        Devuelve la pérdida (None si todavía no aprende).
        """
        loss_value = None
        # no se aprende hasta tener al menos un minilote
        if len(self.replay_buffer) >= self.batch_size:
            # 6.2.4 Muestreo
            states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
            # 6.2.5 Targets con la red target: y = r + gamma * max_a Q^(s', a), o y = r si chocó
            with torch.no_grad():
                if self.double_dqn:
                    # Double DQN: Q elige la acción y Q^ la evalúa, para no sobreestimar
                    next_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
                    max_next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
                else:
                    max_next_q = self.target_net(next_states).max(dim=1).values
                targets = rewards + self.gamma * max_next_q * (1 - dones)
            # Q(s, a) de la red online en la acción tomada
            q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            # 6.2.6 Pérdida
            loss = self.loss_function(q_values, targets)
            # 6.2.7 Actualización de la red online
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            loss_value = loss.item()
        # 6.2.8 Cada target_update_freq pasos, Q -> Q^
        if total_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return loss_value

    def train(self, total_episodes, checkpoint_prefix=None):
        """
        6.2.9 Bucle de entrenamiento. Guarda las medidas de cada episodio y de los tests inline
        (ejercicios 5.3 y 5.4 de la práctica).
        """
        train_results = {'episode': [], 'total_reward': [], 'steps': [], 'crashed': [],
                         'mean_speed': [], 'epsilon': [], 'loss': []}
        inline_test_results = {'episode': [], 'total_steps': [], 'mean_reward': [], 'std_reward': [],
                               'crash_rate': [], 'mean_steps': [], 'mean_speed': []}
        total_steps = 0
        pbar = tqdm(range(total_episodes), desc='Entrenando DQN', colour='green')
        for episode in pbar:
            epsilon = self.epsilon(episode, total_episodes)
            # semilla solo en el primer reset; 1000 + seed para no repetir el tráfico de los tests
            seed = 1000 + self.seed if episode == 0 else None
            state, info = self.env.reset(seed=seed)
            total_reward = 0
            speeds = []
            losses = []
            while True:
                total_steps += 1
                # 6.2.2 Acción
                action = self.act(state, epsilon)
                # 6.2.3 Aplicar la acción y guardar la experiencia
                next_state, reward, terminated, truncated, info = self.env.step(action)
                self.replay_buffer.store(state, action, reward, next_state, terminated)
                # 6.2.4 a 6.2.8
                loss = self.train_networks(total_steps)
                if loss is not None:
                    losses.append(loss)
                total_reward += reward
                speeds.append(info['speed'])
                state = next_state
                if terminated or truncated:
                    break
            train_results['episode'].append(episode)
            train_results['total_reward'].append(float(total_reward))
            train_results['steps'].append(len(speeds))
            train_results['crashed'].append(bool(info['crashed']))
            train_results['mean_speed'].append(float(np.mean(speeds)))
            train_results['epsilon'].append(epsilon)
            train_results['loss'].append(float(np.mean(losses)) if losses else None)
            test_summary = self.inline_test(episode)
            if test_summary is not None:
                test_summary['total_steps'] = total_steps
                for key in inline_test_results:
                    inline_test_results[key].append(test_summary[key])
            # copia del modelo: <checkpoint_prefix>_ep1000.pt, _ep2000.pt...
            if self.checkpoint_every and checkpoint_prefix and (episode + 1) % self.checkpoint_every == 0:
                self.save_model(filename=f"{checkpoint_prefix}_ep{episode + 1}.pt")
            pbar.set_postfix(epsilon=f"{epsilon:.2f}",
                             mean_train_reward=f"{np.mean(train_results['total_reward'][-100:]):.1f}",
                             mean_test_reward=f"{inline_test_results['mean_reward'][-1]:.1f}")
        return {'train': train_results, 'inline_test': inline_test_results}

    def test(self, total_episodes, print_info=True, first_seed=0):
        """
        Test con la política voraz y sin aprender. El episodio i usa la semilla first_seed + i
        (0, 1, 2... como los baselines, para que el tráfico sea el mismo).
        """
        results = {'total_reward': [], 'steps': [], 'crashed': [], 'mean_speed': []}
        for episode in range(first_seed, first_seed + total_episodes):
            state, info = self.test_env.reset(seed=episode)
            total_reward = 0
            speeds = []
            while True:
                action = self.act(state, epsilon=0.0)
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
        """
        Test inline (ejercicio 5.3): cada training_tests[0] episodios, training_tests[1] episodios
        de test, siempre con el mismo tráfico.
        """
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
                       f" | velocidad {summary['mean_speed']:4.1f} m/s")
            return summary
        return None

    def save_model(self, filename):
        """Guarda los pesos de la red Q, junto con su tamaño y si es Dueling, para poder reconstruirla."""
        folder = os.path.dirname(filename)
        if folder:
            os.makedirs(folder, exist_ok=True)
        torch.save({'hidden_layer_sizes': self.hidden_layer_sizes, 'dueling': self.dueling,
                    'q_net': self.q_net.state_dict()}, filename)

    def read_model(self, filename):
        """Carga una red guardada con save_model (solo para hacer tests)."""
        checkpoint = torch.load(filename)
        self.hidden_layer_sizes = tuple(checkpoint['hidden_layer_sizes'])
        # los modelos anteriores a Dueling no tienen la clave
        self.dueling = checkpoint.get('dueling', False)
        state_dim = int(np.prod(self.env.observation_space.shape))
        network_class = DuelingQNetwork if self.dueling else QNetwork
        self.q_net = network_class(state_dim, self.action_dim, self.hidden_layer_sizes)
        self.q_net.load_state_dict(checkpoint['q_net'])
        self.target_net = copy.deepcopy(self.q_net)

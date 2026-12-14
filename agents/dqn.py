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
    Por defecto, perceptrón multicapa 25 -> 256 -> 256 -> 5 con ReLU.
    """
    def __init__(self, state_dim, action_dim, hidden_layer_sizes=(256, 256)):
        super().__init__()
        # el estado llega como una matriz 5x5: Flatten la convierte en un vector de 25 números
        layers = [nn.Flatten()]
        input_size = state_dim
        for hidden_size in hidden_layer_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size
        # capa de salida SIN activación: un Q-valor puede ser cualquier número real
        layers.append(nn.Linear(input_size, action_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, state):
        return self.layers(state)


class DuelingQNetwork(nn.Module):
    """
    Red Dueling (Wang et al., 2016). Q(s, a) se separa en dos partes:
      - V(s): cuánto vale el estado, haga lo que haga (¿hay peligro delante?)
      - A(s, a): cuánto mejor o peor es cada acción que la media en ese estado
    y se juntan con Q(s, a) = V(s) + A(s, a) - media_a A(s, a).
    Las capas ocultas son comunes (el "tronco") y al final hay dos cabezas lineales, una para V y otra para A.
    Ventaja que se espera: V se aprende con TODAS las transiciones, sea cual sea la acción tomada,
    así que el valor de los estados peligrosos se aprende antes, aunque cada acción se haya probado poco.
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
        self.value_head = nn.Linear(input_size, 1)                # V(s): un número por estado
        self.advantage_head = nn.Linear(input_size, action_dim)   # A(s, a): uno por acción

    def forward(self, state):
        features = self.trunk(state)
        value = self.value_head(features)            # forma (lote, 1)
        advantages = self.advantage_head(features)   # forma (lote, 5)
        # restar la media de las ventajas: si no, V y A no son únicas (se podría sumar una
        # constante a V y restarla de todas las A y Q saldría igual), y la red no sabría cuál aprender
        return value + advantages - advantages.mean(dim=1, keepdim=True)


class ReplayBuffer:
    """
    Memoria de repetición (Tema 7, apartado 5).
    Guarda las últimas `capacity` transiciones (s, a, r, s', fin) y devuelve
    minilotes sorteados al azar: así se rompe la correlación entre pasos seguidos.
    Los vectores se reservan de antemano y se escriben con un puntero circular:
    cuando la memoria se llena, cada transición nueva sobrescribe a la más antigua.
    """
    def __init__(self, capacity, state_shape):
        self.capacity = capacity
        self.states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.position = 0  # dónde se escribe la siguiente transición
        self.size = 0      # cuántas transiciones hay guardadas

    def store(self, state, action, reward, next_state, done):
        # done = True solo si ha chocado (terminated); si se acaba el tiempo
        # (truncated) el futuro sigue contando, así que se guarda como False
        p = self.position
        self.states[p] = state
        self.actions[p] = action
        self.rewards[p] = reward
        self.next_states[p] = next_state
        self.dones[p] = float(done)
        # avanzar el puntero; al llegar al final, volver a 0
        self.position = (p + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        # índices al azar entre las transiciones guardadas
        indices = np.random.randint(0, self.size, size=batch_size)
        return (torch.as_tensor(self.states[indices]),
                torch.as_tensor(self.actions[indices]),
                torch.as_tensor(self.rewards[indices]),
                torch.as_tensor(self.next_states[indices]),
                torch.as_tensor(self.dones[indices]))

    def __len__(self):
        return self.size


# Hiperparámetros de la práctica de LunarLander, que eran los valores por defecto hasta el 2026-11-30.
# Para repetir un experimento antiguo: configs/dqn_final.yml, sección practica. Se queda aquí
# porque plot_results_html.py lo usa para leer los .json más antiguos, que no guardaban todos los valores.
PRACTICA_PARAMS = {'gamma': 0.99, 'learning_rate': 0.0005, 'hidden_layer_sizes': (64, 64),
                   'batch_size': 64, 'replay_buffer_size': 50000, 'target_update_freq': 250}


class DQNAgent:
    """
    Agente DQN. Sigue los pasos del apartado 6.2 de la práctica de Q-learning II.
    Todos los hiperparámetros llegan en el diccionario params (como en la práctica);
    si falta alguno, se usa el valor por defecto.
    Valores por defecto (desde el 2026-12-01): los del ejemplo oficial de HighwayEnv para DQN
    (scripts/sb3_highway_dqn.py del repositorio Farama-Foundation/HighwayEnv). La exploración
    (epsilon) no la fija ese ejemplo, así que se mantiene la de la práctica.
    Hasta el 2026-11-30 los valores por defecto eran los de la práctica de LunarLander:
    gamma 0.99, red (64, 64), batch 64, memoria 50000, copia Q -> Q^ cada 250 pasos (ver PRACTICA_PARAMS).
    """
    def __init__(self, environment, params={}, test_environment=None):
        self.env = environment
        # entorno aparte para los tests. Los tests usan semillas fijas, y re-sembrar el entorno
        # de entrenamiento haría que, después de cada test, se repitiese siempre el mismo tráfico.
        # Además, así se evalúa siempre con la recompensa original aunque al entrenar se cambie.
        # Si no se da, se usa el mismo (vale para solo evaluar, como en highway_test.py)
        self.test_env = test_environment if test_environment is not None else environment
        # hiperparámetros
        self.gamma = params.get('gamma', 0.8)                       # factor de descuento
        self.learning_rate = params.get('learning_rate', 0.0005)    # tamaño de cada corrección de los pesos
        self.hidden_layer_sizes = params.get('hidden_layer_sizes', (256, 256))
        self.batch_size = params.get('batch_size', 32)              # transiciones por minilote
        self.replay_buffer_size = params.get('replay_buffer_size', 15000)
        self.target_update_freq = params.get('target_update_freq', 50)  # pasos entre copias Q -> Q^
        self.epsilon_max = params.get('epsilon_max', 1.0)
        self.epsilon_min = params.get('epsilon_min', 0.01)
        self.epsilon_percentage = params.get('epsilon_percentage', 0.25)  # % de episodios para llegar a epsilon_min
        self.training_tests = params.get('training_tests', (50, 10))  # cada 50 episodios, test de 10 episodios
        # cada cuántos episodios se guarda una copia del modelo durante el entrenamiento (0 = nunca).
        # Sirve para estudiar después cómo cambia la política a lo largo del entrenamiento
        self.checkpoint_every = params.get('checkpoint_every', 0)
        self.seed = params.get('seed', 0)
        # variante del algoritmo: False = DQN (el de la práctica), True = Double DQN (van Hasselt et al., 2016)
        self.double_dqn = params.get('double_dqn', False)
        # arquitectura de la red: False = red Q normal, True = red Dueling (Wang et al., 2016)
        self.dueling = params.get('dueling', False)
        # semillas: con la misma semilla, el entrenamiento sale exactamente igual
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
        # cómo se corrigen los pesos de la red online: optimizador Adam (el mismo que usa
        # el MLPRegressor de la práctica, solver="adam") y pérdida de error cuadrático medio
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.learning_rate)
        self.loss_function = nn.MSELoss()

    def get_params(self):
        """
        Todos los hiperparámetros con los que se ha creado el agente (también los que se quedaron
        por defecto). Se guardan en el .json de cada entrenamiento para la tabla de plot_results_html.py.
        """
        return {'gamma': self.gamma, 'learning_rate': self.learning_rate,
                'hidden_layer_sizes': list(self.hidden_layer_sizes), 'batch_size': self.batch_size,
                'replay_buffer_size': self.replay_buffer_size, 'target_update_freq': self.target_update_freq,
                'epsilon_max': self.epsilon_max, 'epsilon_min': self.epsilon_min,
                'epsilon_percentage': self.epsilon_percentage, 'training_tests': list(self.training_tests),
                'seed': self.seed, 'double_dqn': self.double_dqn, 'dueling': self.dueling,
                'checkpoint_every': self.checkpoint_every}

    def epsilon(self, episode, total_episodes):
        """
        Decaimiento geométrico, como EpsilonGreedyGeom de la práctica: epsilon pasa de
        epsilon_max a epsilon_min en el primer epsilon_percentage de los episodios.
        """
        target_episodes = self.epsilon_percentage * total_episodes
        decay = (self.epsilon_min / self.epsilon_max) ** (1.0 / target_episodes)
        return max(self.epsilon_min, self.epsilon_max * decay ** episode)

    @torch.no_grad()
    def act(self, state, epsilon=0.0):
        """
        6.2.2 Cálculo de acciones: estrategia epsilon-greedy.
        Con epsilon=0 la política es voraz (la que se usa en los tests).
        """
        # explorar: con probabilidad epsilon, una acción al azar
        if np.random.rand() < epsilon:
            return int(np.random.randint(self.action_dim))
        # explotar: la acción con mayor Q-valor según la red online
        state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)  # añadir la dimensión del lote
        q_values = self.q_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def train_networks(self, total_steps):
        """
        Pasos 6.2.4 a 6.2.8 de la práctica (en el Tema 7 se llama update).
        Se llama una vez en cada paso del entorno. Devuelve la pérdida (None si aún no aprende).
        """
        loss_value = None
        # no se aprende hasta tener en la memoria al menos un minilote
        if len(self.replay_buffer) >= self.batch_size:
            # 6.2.4 Muestreo: un minilote al azar de la memoria
            states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
            # 6.2.5 Targets y, calculados con la red target Q^:
            #   y = r                             si el episodio terminó (choque)
            #   y = r + gamma * max_a Q^(s', a)   en otro caso
            # (1 - dones) vale 0 si terminó: así se anula el término del futuro
            with torch.no_grad():
                if self.double_dqn:
                    # Double DQN: y = r + gamma * Q^(s', argmax_a Q(s', a))
                    # la red online Q ELIGE la mejor acción en s' y la red target Q^ la EVALÚA.
                    # Con el max de una sola red, el ruido positivo de sus estimaciones se cuela
                    # en el objetivo (sobreestimación); con dos redes es menos probable que las dos
                    # se equivoquen hacia arriba en la misma acción
                    next_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
                    max_next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
                else:
                    max_next_q = self.target_net(next_states).max(dim=1).values
                targets = rewards + self.gamma * max_next_q * (1 - dones)
            # Q(s, a) de la red online, solo en la acción que se tomó en cada transición
            q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            # 6.2.6 Pérdida: L = (Q(s, a) - y)^2, en media sobre el minilote
            loss = self.loss_function(q_values, targets)
            # 6.2.7 Actualización de la red online: un paso de descenso de gradiente
            self.optimizer.zero_grad()  # borrar los gradientes del paso anterior
            loss.backward()             # calcular los gradientes de la pérdida
            self.optimizer.step()       # mover los pesos en contra del gradiente
            loss_value = loss.item()
        # 6.2.8 Cada target_update_freq pasos, se copian los pesos de Q en Q^
        if total_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return loss_value

    def train(self, total_episodes, checkpoint_prefix=None):
        """
        Bucle de entrenamiento. 6.2.9 Iteración: en cada paso de cada episodio se repiten
        los pasos 6.2.2 a 6.2.8. Como piden los ejercicios 5.3 y 5.4 de la práctica, se guardan
        las medidas de cada episodio y de los tests inline, y se enseñan en la barra de tqdm.
        """
        # medidas de cada episodio de entrenamiento (ruidosas: incluyen acciones al azar)
        train_results = {'episode': [], 'total_reward': [], 'steps': [], 'crashed': [],
                         'mean_speed': [], 'epsilon': [], 'loss': []}
        # medidas de cada test inline (política voraz, sin acciones al azar)
        inline_test_results = {'episode': [], 'total_steps': [], 'mean_reward': [], 'std_reward': [],
                               'crash_rate': [], 'mean_steps': [], 'mean_speed': []}
        total_steps = 0
        pbar = tqdm(range(total_episodes), desc='Entrenando DQN', colour='green')
        for episode in pbar:
            epsilon = self.epsilon(episode, total_episodes)
            # semilla del tráfico de entrenamiento solo en el primer reset; después el entorno sigue
            # su secuencia. 1000 + seed: así nunca coincide con el tráfico de los tests (semillas 0, 1, 2...)
            seed = 1000 + self.seed if episode == 0 else None
            state, info = self.env.reset(seed=seed)
            total_reward = 0
            speeds = []
            losses = []
            while True:
                total_steps += 1
                # 6.2.2 Cálculo de la acción (epsilon-greedy)
                action = self.act(state, epsilon)
                # 6.2.3 Aplicamos la acción y guardamos la experiencia
                # (fin = solo si ha chocado; si se acaba el tiempo, el futuro sigue contando)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                self.replay_buffer.store(state, action, reward, next_state, terminated)
                # 6.2.4 a 6.2.8: aprender de un minilote y, cada N pasos, copiar Q -> Q^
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
            # pérdida media del episodio (None mientras la memoria no llega a un minilote)
            train_results['loss'].append(float(np.mean(losses)) if losses else None)
            # cada training_tests[0] episodios, test inline
            test_summary = self.inline_test(episode)
            if test_summary is not None:
                test_summary['total_steps'] = total_steps  # pasos de entrenamiento hasta este test
                for key in inline_test_results:
                    inline_test_results[key].append(test_summary[key])
            # copia del modelo cada checkpoint_every episodios: <checkpoint_prefix>_ep1000.pt, _ep2000.pt...
            # (guardar no toca los generadores aleatorios: el entrenamiento sale igual que sin copias)
            if self.checkpoint_every and checkpoint_prefix and (episode + 1) % self.checkpoint_every == 0:
                self.save_model(filename=f"{checkpoint_prefix}_ep{episode + 1}.pt")
            # barra de progreso: como en el ejercicio 5.3, con la media de los últimos 100 episodios (ej. 5.4)
            pbar.set_postfix(epsilon=f"{epsilon:.2f}",
                             mean_train_reward=f"{np.mean(train_results['total_reward'][-100:]):.1f}",
                             mean_test_reward=f"{inline_test_results['mean_reward'][-1]:.1f}")
        return {'train': train_results, 'inline_test': inline_test_results}

    def test(self, total_episodes, print_info=True, first_seed=0):
        """
        Test con la política voraz (epsilon = 0), en el entorno de test y sin aprender.
        El episodio i se juega con la semilla first_seed + i. Por defecto first_seed = 0, igual que en
        los baselines: mismo tráfico, comparación justa. Con otro first_seed se ve tráfico distinto
        (solo para mirar el agente en highway_test.py; las medidas del trabajo usan siempre 0).
        Devuelve las mismas medidas que highway_baselines.evaluate.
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
        Test inline (ejercicio 5.3): cada training_tests[0] episodios de entrenamiento se juegan
        training_tests[1] episodios de test. Siempre con las semillas 0, 1, 2...: el mismo tráfico
        en todos los tests inline, así que si el resultado cambia es porque ha cambiado la política.
        """
        if episode % self.training_tests[0] == 0:
            results = self.test(total_episodes=self.training_tests[1], print_info=False)
            summary = {'episode': episode,
                       'mean_reward': float(np.mean(results['total_reward'])),
                       'std_reward': float(np.std(results['total_reward'])),
                       'crash_rate': float(np.mean(results['crashed'])),
                       'mean_steps': float(np.mean(results['steps'])),
                       'mean_speed': float(np.mean(results['mean_speed']))}
            # tqdm.write en vez de print, para no romper la barra de progreso
            tqdm.write(f"INLINE TEST episodio {episode:4d} | retorno {summary['mean_reward']:5.1f} ± {summary['std_reward']:4.1f}"
                       f" | choques {100 * summary['crash_rate']:3.0f} % | pasos {summary['mean_steps']:4.1f}"
                       f" | velocidad {summary['mean_speed']:4.1f} m/s")
            return summary
        return None

    def save_model(self, filename):
        """
        Guarda la red online Q en un archivo, como save_model de la práctica.
        La práctica guarda el MLPRegressor entero con pickle; en PyTorch lo habitual es guardar
        solo los pesos (state_dict). Los pesos no dicen qué forma tiene la red, así que también
        se guarda hidden_layer_sizes, para poder reconstruirla igual al leerla.
        """
        folder = os.path.dirname(filename)
        if folder:
            os.makedirs(folder, exist_ok=True)
        # también se guarda si es Dueling: es otra arquitectura y hay que saberlo para reconstruirla
        torch.save({'hidden_layer_sizes': self.hidden_layer_sizes, 'dueling': self.dueling,
                    'q_net': self.q_net.state_dict()}, filename)

    def read_model(self, filename):
        """
        Carga una red guardada con save_model, como read_model de la práctica.
        Se reconstruye la red con el tamaño guardado (puede no coincidir con el de params),
        se cargan los pesos y la red target Q^ pasa a ser una copia de Q.
        Solo se cargan las redes: sirve para hacer tests, no para seguir entrenando.
        """
        checkpoint = torch.load(filename)
        self.hidden_layer_sizes = tuple(checkpoint['hidden_layer_sizes'])
        # los modelos guardados antes de añadir Dueling no tienen la clave: eran redes Q normales
        self.dueling = checkpoint.get('dueling', False)
        state_dim = int(np.prod(self.env.observation_space.shape))
        network_class = DuelingQNetwork if self.dueling else QNetwork
        self.q_net = network_class(state_dim, self.action_dim, self.hidden_layer_sizes)
        self.q_net.load_state_dict(checkpoint['q_net'])
        self.target_net = copy.deepcopy(self.q_net)

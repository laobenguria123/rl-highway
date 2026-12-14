"""
    PPO (Proximal Policy Optimization) para highway-fast-v0, con PyTorch.
    Idea (Tema 7, parte 2): en lugar de aprender Q y elegir la acción con el máximo (DQN), se aprende
    directamente la política, una red que da la probabilidad de cada acción (el actor), con ayuda de
    otra red que estima cuánto vale cada estado (el crítico).
    PPO reutiliza cada lote varias veces sin alejarse demasiado de la política que lo recogió
    (Tema 7, parte 2, págs. 57-58).
"""
import os
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from tqdm import tqdm


def mlp(input_size, hidden_layer_sizes, output_size):
    """
    Perceptrón multicapa con ReLU, como la red Q de dqn.py: Flatten (el estado llega como una matriz 5x5)
    -> capas ocultas -> capa de salida SIN activación. Lo usan las dos redes de PPO.
    """
    layers = [nn.Flatten()]
    for hidden_size in hidden_layer_sizes:
        layers.append(nn.Linear(input_size, hidden_size))
        layers.append(nn.ReLU())
        input_size = hidden_size
    layers.append(nn.Linear(input_size, output_size))
    return nn.Sequential(*layers)


class CategoricalPolicy(nn.Module):
    """
    El actor (Tema 7, parte 2, pág. 23): entra un estado y sale un logit por acción.
    No lleva softmax al final: Categorical(logits=...) lo aplica por dentro, y además sabe sortear una
    acción (sample) y dar el logaritmo de su probabilidad (log_prob) sin calcular log(0).
    Por defecto, 25 -> 256 -> 256 -> 5.
    """
    def __init__(self, state_dim, action_dim, hidden_layer_sizes=(256, 256)):
        super().__init__()
        self.net = mlp(state_dim, hidden_layer_sizes, action_dim)

    def distribution(self, states):
        # la política pi(. | s): una distribución sobre las 5 acciones para cada estado del lote
        return Categorical(logits=self.net(states))

    def forward(self, states, actions):
        # log pi(a_t | s_t) de las acciones que se tomaron: es lo que necesita la pérdida del actor
        distribution = self.distribution(states)
        log_probabilities = distribution.log_prob(actions)
        return distribution, log_probabilities


class ValueNetwork(nn.Module):
    """
    El crítico (Tema 7, parte 2, pág. 40): entra un estado y sale UN número, V(s), el retorno esperado
    desde ahí siguiendo la política. Es una regresión, con la salida lineal, como la red Q de la parte 1.
    Por defecto, 25 -> 256 -> 256 -> 1.
    """
    def __init__(self, state_dim, hidden_layer_sizes=(256, 256)):
        super().__init__()
        self.net = mlp(state_dim, hidden_layer_sizes, 1)

    def forward(self, states):
        # squeeze(-1): de forma (lote, 1) a (lote,), un número por estado
        return self.net(states).squeeze(-1)


class RolloutBuffer:
    """
    El lote de PPO: los n_steps últimos pasos jugados con la política actual (Tema 7, parte 2, pág. 68).
    A diferencia de la memoria de repetición de DQN, no guarda datos antiguos: se llena, se usa
    n_epochs veces y se vacía. Además de (s, a, r, s', fin) guarda log pi_antigua(a | s), que será el
    denominador del cociente rho (pág. 59) y no cambia durante las pasadas.
    Dos marcas de fin distintas (ver generalized_advantage_estimation):
      - terminated: el episodio acabó por un choque -> el futuro vale 0;
      - episode_end: el episodio acabó por lo que sea (choque o fin del tiempo) -> el paso siguiente del
        lote ya es de otro episodio, así que la ventaja no puede seguir sumando más allá.
    """
    def __init__(self):
        self.clear()

    def clear(self):
        self.states, self.actions, self.log_probs, self.rewards = [], [], [], []
        self.next_states, self.terminated, self.episode_end = [], [], []

    def store(self, state, action, log_prob, reward, next_state, terminated, episode_end):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.terminated.append(float(terminated))
        self.episode_end.append(float(episode_end))

    def __len__(self):
        return len(self.states)

    def tensors(self):
        """Todo el lote como tensores de PyTorch."""
        def as_tensor(values, dtype=torch.float32):
            return torch.as_tensor(np.array(values), dtype=dtype)
        return (as_tensor(self.states), as_tensor(self.actions, torch.int64), as_tensor(self.log_probs),
                as_tensor(self.rewards), as_tensor(self.next_states), as_tensor(self.terminated),
                as_tensor(self.episode_end))


def generalized_advantage_estimation(rewards, values, next_values, terminated, episode_end, gamma, lam):
    """
    GAE (Tema 7, parte 2, págs. 53-55): A_t = delta_t + gamma * lambda * A_(t+1), recorriendo el lote
    hacia atrás, con delta_t = r_(t+1) + gamma * V(s_(t+1)) - V(s_t), el error TD.
    Cambio respecto al código del tema, que usa una sola marca 'dones' y toma V(s_(t+1)) del paso
    siguiente del lote: así un final por TIEMPO se trataría como un choque (futuro = 0). Aquí, como en
    nuestro DQN, solo el choque anula el futuro:
      - delta usa V(s') del estado al que se llegó DE VERDAD (next_values), multiplicado por
        (1 - terminated): si acaba el tiempo, el futuro existe aunque no lo veamos;
      - la suma se corta con (1 - episode_end): si el episodio acabó, por choque o por tiempo,
        el paso t+1 del lote es de otro episodio y no tiene nada que ver con este.
    Dentro de un episodio next_values[t] = values[t+1] y sale exactamente la fórmula del tema.
    """
    advantages = torch.zeros_like(rewards)
    A = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]
        A = delta + gamma * lam * (1.0 - episode_end[t]) * A
        advantages[t] = A
    return advantages


class PPOAgent:
    """
    Agente PPO. Misma estructura que DQNAgent (params, train, test, inline_test, save_model, read_model)
    para usar los mismos scripts; por dentro, el algoritmo del Tema 7, parte 2 (pseudocódigo de la pág. 70):
      1. recoger n_steps pasos con la política actual, guardando log pi(a | s);
      2. ventajas con GAE, una sola vez y sin gradiente;
      3. n_epochs pasadas por minilotes barajados: actor con el objetivo recortado, crítico con su regresión;
      4. descartar los datos.
    Valores por defecto: los del ejemplo oficial de HighwayEnv para PPO (scripts/sb3_highway_ppo.py,
    leído el 2026-12-05): red 256x256 para cada red, lr 5e-4, gamma 0.8, minilotes de 64, 10 pasadas y
    768 pasos por lote (allí 6 entornos x 128 pasos; aquí 1 entorno x 768). Lo que ese ejemplo no fija,
    con los valores del tema (pág. 70), que son también los de SB3: clip_epsilon 0.2 y lambda 0.95.
    """
    def __init__(self, environment, params={}, test_environment=None):
        self.env = environment
        # entorno de test aparte, por lo mismo que en DQNAgent (semillas fijas y recompensa original)
        self.test_env = test_environment if test_environment is not None else environment
        # hiperparámetros
        self.gamma = params.get('gamma', 0.8)
        self.learning_rate = params.get('learning_rate', 0.0005)   # el mismo para las dos redes
        self.hidden_layer_sizes = params.get('hidden_layer_sizes', (256, 256))
        self.n_steps = params.get('n_steps', 768)                  # pasos por lote (rollout)
        self.minibatch_size = params.get('minibatch_size', 64)
        self.n_epochs = params.get('n_epochs', 10)                 # K: pasadas sobre cada lote
        self.clip_epsilon = params.get('clip_epsilon', 0.2)        # recorte de rho a [1 - eps, 1 + eps]
        self.lam = params.get('lam', 0.95)                         # lambda de GAE
        # dos "trucos" de estabilidad de SB3 (stable_baselines3/ppo/ppo.py), desactivados por defecto para que
        # los lotes anteriores al 2026-12-05 se reproduzcan igual:
        #  - normalize_advantages: en cada minilote, A <- (A - media) / (desv + 1e-8). Así la escala del paso
        #    del actor no depende de la escala de las recompensas, y la mitad de las acciones del minilote
        #    se refuerzan y la otra mitad se debilitan
        #  - max_grad_norm: si la norma del gradiente pasa de este valor, se reescala (0 = sin recorte; SB3 usa
        #    0.5). Evita pasos enormes cuando un minilote trae ventajas o errores muy grandes
        self.normalize_advantages = params.get('normalize_advantages', False)
        self.max_grad_norm = params.get('max_grad_norm', 0)
        # límite de pasos de entrenamiento (0 = sin límite: manda total_episodes). El ejemplo oficial
        # cuenta pasos (total_timesteps), no episodios
        self.total_timesteps = params.get('total_timesteps', 0)
        self.training_tests = params.get('training_tests', (50, 10))
        self.checkpoint_every = params.get('checkpoint_every', 0)
        self.seed = params.get('seed', 0)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        # el actor y el crítico, cada uno con su optimizador (págs. 42-43: dos redes, dos pérdidas)
        state_dim = int(np.prod(self.env.observation_space.shape))   # 25
        self.action_dim = self.env.action_space.n                     # 5
        self.policy_net = CategoricalPolicy(state_dim, self.action_dim, self.hidden_layer_sizes)
        self.value_net = ValueNetwork(state_dim, self.hidden_layer_sizes)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.value_optimizer = torch.optim.Adam(self.value_net.parameters(), lr=self.learning_rate)
        self.buffer = RolloutBuffer()

    def get_params(self):
        return {'algorithm': 'ppo', 'gamma': self.gamma, 'learning_rate': self.learning_rate,
                'hidden_layer_sizes': list(self.hidden_layer_sizes), 'n_steps': self.n_steps,
                'minibatch_size': self.minibatch_size, 'n_epochs': self.n_epochs,
                'clip_epsilon': self.clip_epsilon, 'lam': self.lam, 'total_timesteps': self.total_timesteps,
                'normalize_advantages': self.normalize_advantages, 'max_grad_norm': self.max_grad_norm,
                'training_tests': list(self.training_tests), 'seed': self.seed,
                'checkpoint_every': self.checkpoint_every}

    @torch.no_grad()
    def act(self, state, greedy=False):
        """
        Al entrenar, la acción se SORTEA con pi(. | s): la exploración va dentro de la política, sin epsilon
        (pág. 23). Devuelve también log pi(a | s), el denominador de rho, que se guarda en el lote.
        En los tests (greedy=True), la acción más probable, como deterministic=True en SB3.
        """
        state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        distribution = self.policy_net.distribution(state_tensor)
        action = distribution.probs.argmax(dim=1) if greedy else distribution.sample()
        return int(action.item()), float(distribution.log_prob(action).item()), float(distribution.entropy().item())

    def update(self):
        """
        Pasos 2 y 3 del pseudocódigo (págs. 70-72). Devuelve las pérdidas medias del actor y del crítico.
        """
        states, actions, old_log_probs, rewards, next_states, terminated, episode_end = self.buffer.tensors()
        # 2. GAE: una sola vez y sin gradiente. V(s) y V(s') con el crítico de ANTES de las pasadas
        with torch.no_grad():
            values = self.value_net(states)
            next_values = self.value_net(next_states)
            advantages = generalized_advantage_estimation(rewards, values, next_values, terminated,
                                                          episode_end, self.gamma, self.lam)
            value_targets = advantages + values    # y_t = A_t + V(s_t) (pág. 55)
        # 3. K pasadas por minilotes barajados; old_log_probs, advantages y value_targets fijos
        n = len(states)
        indices = np.arange(n)
        policy_losses, value_losses = [], []
        for epoch in range(self.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, n, self.minibatch_size):
                idx = indices[start:start + self.minibatch_size]
                policy_losses.append(self.update_actor(states[idx], actions[idx], old_log_probs[idx],
                                                       advantages[idx]))
                value_losses.append(self.update_critic(states[idx], value_targets[idx]))
        # 4. descartar los datos: PPO es on-policy (aproximado), el siguiente lote será de la política nueva
        self.buffer.clear()
        return float(np.mean(policy_losses)), float(np.mean(value_losses))

    def update_actor(self, states, actions, old_log_probs, advantages):
        """
        Objetivo recortado (págs. 64-66 y 73): L = -media de min(rho A, clip(rho, 1 - eps, 1 + eps) A).
        """
        distribution, log_probabilities = self.policy_net(states, actions)
        # rho = pi_theta / pi_antigua, con logaritmos: exp(log p - log q) = p / q (pág. 59)
        ratio = torch.exp(log_probabilities - old_log_probs)
        if self.normalize_advantages and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        policy_loss = -torch.min(unclipped, clipped).mean()
        self.optimizer.zero_grad()
        policy_loss.backward()
        if self.max_grad_norm:
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return policy_loss.item()

    def update_critic(self, states, value_targets):
        """Regresión del crítico hacia el objetivo de GAE (pág. 73)."""
        value_loss = ((self.value_net(states) - value_targets) ** 2).mean()
        self.value_optimizer.zero_grad()
        value_loss.backward()
        if self.max_grad_norm:
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.max_grad_norm)
        self.value_optimizer.step()
        return value_loss.item()

    def train(self, total_episodes, checkpoint_prefix=None):
        """
        Bucle de entrenamiento por episodios, como DQNAgent.train (mismas medidas, tests inline y copias),
        pero el aprendizaje no va por pasos sino por lotes: cada n_steps pasos se llama a update().
        Un lote puede empezar en un episodio y acabar en otro: no importa, GAE lo tiene en cuenta.
        Si total_timesteps > 0, se para al llegar a ese número de pasos (al acabar el episodio en curso).
        En lugar de epsilon se guarda la ENTROPÍA media de la política en el episodio: mide cuánto
        explora (log 5 = 1.61 si las 5 acciones son igual de probables; 0 si siempre elige la misma).
        """
        train_results = {'episode': [], 'total_reward': [], 'steps': [], 'crashed': [],
                         'mean_speed': [], 'entropy': [], 'loss': [], 'value_loss': []}
        inline_test_results = {'episode': [], 'total_steps': [], 'mean_reward': [], 'std_reward': [],
                               'crash_rate': [], 'mean_steps': [], 'mean_speed': []}
        total_steps = 0
        pbar = tqdm(range(total_episodes), desc='Entrenando PPO', colour='green')
        for episode in pbar:
            # tráfico de entrenamiento: 1000 + seed, como en DQNAgent (nunca coincide con el de los tests)
            seed = 1000 + self.seed if episode == 0 else None
            state, info = self.env.reset(seed=seed)
            total_reward, speeds, entropies, policy_losses, value_losses = 0, [], [], [], []
            while True:
                total_steps += 1
                # 1. recoger: sortear la acción con la política actual y guardar log pi(a | s)
                action, log_prob, entropy = self.act(state)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                self.buffer.store(state, action, log_prob, reward, next_state, terminated,
                                  terminated or truncated)
                # cada n_steps pasos, aprender del lote (pasos 2-4)
                if len(self.buffer) == self.n_steps:
                    policy_loss, value_loss = self.update()
                    policy_losses.append(policy_loss)
                    value_losses.append(value_loss)
                total_reward += reward
                speeds.append(info['speed'])
                entropies.append(entropy)
                state = next_state
                if terminated or truncated:
                    break
            train_results['episode'].append(episode)
            train_results['total_reward'].append(float(total_reward))
            train_results['steps'].append(len(speeds))
            train_results['crashed'].append(bool(info['crashed']))
            train_results['mean_speed'].append(float(np.mean(speeds)))
            train_results['entropy'].append(float(np.mean(entropies)))
            # pérdidas de las actualizaciones hechas en este episodio (None si no hubo ninguna)
            train_results['loss'].append(float(np.mean(policy_losses)) if policy_losses else None)
            train_results['value_loss'].append(float(np.mean(value_losses)) if value_losses else None)
            test_summary = self.inline_test(episode)
            if test_summary is not None:
                test_summary['total_steps'] = total_steps
                for key in inline_test_results:
                    inline_test_results[key].append(test_summary[key])
            if self.checkpoint_every and checkpoint_prefix and (episode + 1) % self.checkpoint_every == 0:
                self.save_model(filename=f"{checkpoint_prefix}_ep{episode + 1}.pt")
            pbar.set_postfix(pasos=total_steps, entropia=f"{train_results['entropy'][-1]:.2f}",
                             mean_train_reward=f"{np.mean(train_results['total_reward'][-100:]):.1f}",
                             mean_test_reward=f"{inline_test_results['mean_reward'][-1]:.1f}")
            if self.total_timesteps and total_steps >= self.total_timesteps:
                break
        return {'train': train_results, 'inline_test': inline_test_results}

    def test(self, total_episodes, print_info=True, first_seed=0):
        """El mismo examen que DQNAgent.test: episodio i con la semilla first_seed + i, política voraz."""
        results = {'total_reward': [], 'steps': [], 'crashed': [], 'mean_speed': []}
        for episode in range(first_seed, first_seed + total_episodes):
            state, info = self.test_env.reset(seed=episode)
            total_reward, speeds = 0, []
            while True:
                action, _, _ = self.act(state, greedy=True)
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
        """Igual que DQNAgent.inline_test: cada training_tests[0] episodios, training_tests[1] de test."""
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
        """Guarda las dos redes (pesos) y su tamaño, como DQNAgent.save_model."""
        folder = os.path.dirname(filename)
        if folder:
            os.makedirs(folder, exist_ok=True)
        torch.save({'algorithm': 'ppo', 'hidden_layer_sizes': self.hidden_layer_sizes,
                    'policy_net': self.policy_net.state_dict(), 'value_net': self.value_net.state_dict()},
                   filename)

    def read_model(self, filename):
        """Carga las dos redes guardadas con save_model (para hacer tests, no para seguir entrenando)."""
        checkpoint = torch.load(filename)
        self.hidden_layer_sizes = tuple(checkpoint['hidden_layer_sizes'])
        state_dim = int(np.prod(self.env.observation_space.shape))
        self.policy_net = CategoricalPolicy(state_dim, self.action_dim, self.hidden_layer_sizes)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.value_net = ValueNetwork(state_dim, self.hidden_layer_sizes)
        self.value_net.load_state_dict(checkpoint['value_net'])

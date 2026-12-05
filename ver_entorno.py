"""
    Primer contacto con highway-fast-v0.
    Un agente aleatorio conduce y lo vemos en una ventana (render_mode="human"),
    igual que en las prácticas.
"""
import gymnasium as gym
import highway_env  # al importarlo, registra los entornos de highway en gymnasium


def ver_entorno(total_episodes=3):
    # real_time_rendering: la ventana va a la velocidad real (1 paso del agente = 1 segundo)
    environment = gym.make("highway-fast-v0", render_mode="human")
    for episode in range(total_episodes):
        state, info = environment.reset(seed=episode)
        total_reward = 0
        steps = 0
        while True:
            # agente aleatorio: una de las 5 acciones al azar
            action = environment.action_space.sample()
            # aplicar la acción: el entorno devuelve el siguiente estado y la recompensa
            next_state, reward, terminated, truncated, info = environment.step(action)
            total_reward += reward
            steps += 1
            # terminated: ha chocado o truncated: se acabó el tiempo (30 pasos)
            if terminated or truncated:
                break
            state = next_state
        print(f"Episodio {episode} | pasos: {steps:2d} | retorno: {total_reward:5.2f} | choque: {info['crashed']}")
    environment.close()


if __name__ == "__main__":
    ver_entorno()

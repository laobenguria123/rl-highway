"""
    Baseline humano, como el ejercicio 5.1 de la práctica de Q-learning II:
    conduces tú con el teclado y se guardan las mismas medidas que en los baselines.
    Controles (los de highway-env):
      [ARRIBA] carril izquierdo     [ABAJO] carril derecho
      [DERECHA] acelerar            [IZQUIERDA] frenar
"""
import time
import gymnasium as gym
import highway_env  # registra los entornos de highway en gymnasium
from highway_baselines import print_summary, save

IDLE = 1


def test_human(total_episodes=20):
    # manual_control: el coche obedece al teclado (se ignora la acción que se pasa a step)
    # real_time_rendering: 1 paso = 1 segundo real, para que dé tiempo a reaccionar
    environment = gym.make("highway-fast-v0", render_mode="human",
                           config={"manual_control": True,
                                   "real_time_rendering": True,
                                   "simulation_frequency": 15})
    results = {'total_reward': [], 'steps': [], 'crashed': [], 'mean_speed': []}
    print("Controles: [ARRIBA] carril izq. | [ABAJO] carril dcho. | [DERECHA]    acelerar | [IZQUIERDA] frenar")
    for episode in range(total_episodes):
        # misma semilla que los baselines: el mismo tráfico que en sus primeros episodios
        state, info = environment.reset(seed=episode)
        environment.render()
        print(f"Episodio {episode}: ¡preparado!")
        time.sleep(2)  # dos segundos para prepararse antes de arrancar
        total_reward = 0
        speeds = []
        while True:
            # la acción que se pasa no se usa: manda el teclado
            state, reward, terminated, truncated, info = environment.step(IDLE)
            total_reward += reward
            speeds.append(info['speed'])
            if terminated or truncated:
                break
        results['total_reward'].append(total_reward)
        results['steps'].append(len(speeds))
        results['crashed'].append(bool(info['crashed']))
        results['mean_speed'].append(sum(speeds) / len(speeds))
        print(f"Episodio {episode:2d} | pasos: {len(speeds):2d} | retorno: {total_reward:5.2f} | choque: {info['crashed']}")
    environment.close()
    print_summary('humano', results)
    save('humano', results)


if __name__ == "__main__":
    test_human()

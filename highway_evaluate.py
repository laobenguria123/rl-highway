"""
    Evaluación separada del entrenamiento: carga los modelos guardados de una sección de configs/ y los prueba
    con la política voraz (epsilon = 0) en 100 episodios (semillas 0-99, las del test final y los baselines)
    y con la recompensa ORIGINAL, aunque se entrenara con otra (env_config, castigos).
        python highway_evaluate.py dqn_final
        python highway_evaluate.py batch --curva
    Qué modelos se prueban:
      - si el experimento guardó copias (checkpoint_every), las de 'evaluacion: copias' de la sección: la "fase
        final". Se promedian varias copias porque una sola depende mucho de en qué episodio se cortó;
        con --curva, todas las copias (la curva de aprendizaje medida con 100 episodios);
      - si no, el modelo final de cada semilla (results/models).
    Además de retorno, choques y velocidad, mide el % de pasos con cambio de carril y con SLOWER, y
    clasifica cada choque (quién cambiaba de carril, si el otro coche estaba en la observación).
    Guarda todo en results/analisis/<sección>.json y saca un resumen por pantalla.
"""
import os
import sys
import glob
import json
import argparse
from collections import Counter
from multiprocessing import Pool
import numpy as np
import torch
import gymnasium as gym
import highway_env  # registra los entornos de highway en gymnasium
from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from agents.qlearning import QLearningAgent
from highway_train import load_config, experiment_settings, observation_settings

# acciones: 0 LANE_LEFT, 1 IDLE, 2 LANE_RIGHT, 3 FASTER, 4 SLOWER
LANE_LEFT, LANE_RIGHT, SLOWER = 0, 2, 4


def find_models(exp_name, seed):
    """
    Las copias de un experimento y semilla, {episodio: archivo}; si no hay copias, {None: modelo final}.
    Si se entrenó más de una vez, la más reciente (la fecha va al principio del nombre).
    """
    file_name = f"{exp_name.replace(' ', '_')}_s{seed}"

    def own(path):
        # 'fecha_hora_<file_name>...': evita que '6_coches' coja también los de 've_detras_6_coches'
        return os.path.basename(path).split('_', 2)[2].startswith(file_name)

    checkpoints = {}
    for path in sorted(glob.glob(f"results/models/checkpoints/*_{file_name}_ep*.p*")):
        if own(path):
            episode = int(path.rsplit('_ep', 1)[1].split('.')[0])
            checkpoints[episode] = path            # sorted: la última que se guarda es la más reciente
    if checkpoints:
        return checkpoints
    finals = [p for p in sorted(glob.glob(f"results/models/*_{file_name}.p*")) if own(p) and not p.endswith('.zip')]
    return {None: finals[-1]} if finals else {}


def load_agent(path, environment):
    """El agente que corresponde al archivo: tabla (.pkl), PPO (lo pone en el .pt) o DQN."""
    if path.endswith('.pkl'):
        agent = QLearningAgent(environment)
    elif torch.load(path).get('algorithm') == 'ppo':
        agent = PPOAgent(environment)
    else:
        agent = DQNAgent(environment)
    agent.read_model(path)
    return agent


def greedy_action(agent, state):
    """La acción voraz de cada agente, igual que en su test()."""
    if isinstance(agent, QLearningAgent):
        q_values = agent.q_table.get(agent.discretize_state(state), agent.new_row())
        best = np.flatnonzero(q_values == q_values.max())
        return 1 if 1 in best else int(best[0])      # empate: IDLE si está entre las mejores
    if isinstance(agent, PPOAgent):
        return agent.act(state, greedy=True)[0]
    return agent.act(state, epsilon=0.0)


def visible(environment):
    """Los coches que entran en la observación ahora mismo (la misma llamada que hace la librería)."""
    u = environment.unwrapped
    observation = u.observation_type
    return u.road.close_vehicles_to(observation.observer_vehicle, u.PERCEPTION_DISTANCE,
                                    count=observation.vehicles_count - 1, see_behind=observation.see_behind)


def classify_crash(environment, action):
    """Con quién y cómo ha chocado: el coche chocado más cercano y quién estaba cambiando de carril."""
    u = environment.unwrapped
    ego = u.vehicle
    others = [v for v in u.road.vehicles if v is not ego and v.crashed]
    if not others:
        return None, 'sin pareja'
    other = min(others, key=lambda v: np.linalg.norm(v.position - ego.position))
    ego_changing = action in (LANE_LEFT, LANE_RIGHT) or ego.lane_index != ego.target_lane_index
    other_changing = other.lane_index != getattr(other, 'target_lane_index', other.lane_index)
    ahead = other.position[0] > ego.position[0]
    if ego_changing and not other_changing:
        kind = 'agente cambia de carril, choca con ' + ('uno de delante' if ahead else 'uno que viene por detrás')
    elif other_changing and not ego_changing:
        kind = 'el otro se le cambia encima'
    elif other_changing and ego_changing:
        kind = 'los dos cambian a la vez'
    else:
        kind = 'mismo carril: ' + ('alcanza al de delante' if ahead else 'le alcanzan por detrás')
    return other, kind


def evaluate_model(job, total_episodes=100):
    """100 episodios voraces de un modelo. Se ejecuta en un proceso aparte."""
    exp_name, seed, episode, path, see_behind, vehicles_count = job
    torch.set_num_threads(1)
    environment = gym.make('highway-fast-v0', config=observation_settings(see_behind, vehicles_count))
    agent = load_agent(path, environment)
    rewards, crashed, speeds, lane_changes, slower, steps, crashes = [], [], [], 0, 0, 0, []
    for test_episode in range(total_episodes):
        state, _ = environment.reset(seed=test_episode)
        total_reward, episode_speeds, seen_steps = 0.0, [], {}
        while True:
            # cuántos pasos seguidos lleva cada coche en la observación (para saber si vio venir el choque)
            seen_steps = {id(v): seen_steps.get(id(v), 0) + 1 for v in visible(environment)}
            action = greedy_action(agent, state)
            state, reward, terminated, truncated, info = environment.step(action)
            total_reward += reward
            episode_speeds.append(info['speed'])
            steps += 1
            lane_changes += action in (LANE_LEFT, LANE_RIGHT)
            slower += action == SLOWER
            if terminated or truncated:
                break
        rewards.append(total_reward)
        crashed.append(info['crashed'])
        speeds.append(np.mean(episode_speeds))
        if info['crashed']:
            other, kind = classify_crash(environment, action)
            crashes.append({'episodio': test_episode, 'tipo': kind,
                            'visto': other is not None and id(other) in seen_steps,
                            'pasos_visto': seen_steps.get(id(other), 0) if other is not None else 0})
    environment.close()
    return {'exp_name': exp_name, 'seed': seed, 'episode': episode, 'model': os.path.basename(path),
            'reward': float(np.mean(rewards)), 'reward_std': float(np.std(rewards)),
            'crash': 100 * float(np.mean(crashed)), 'speed': float(np.mean(speeds)),
            'lane_change': 100 * lane_changes / steps, 'slower': 100 * slower / steps, 'crashes': crashes}


def print_report(name, rows, final_episodes):
    """Resumen de un experimento: curva (si hay varias copias), fase final por semillas y tipos de choque."""
    print(f"\n=== {name} ===")
    episodes = sorted({r['episode'] for r in rows if r['episode'] is not None})
    if len(episodes) > 1:
        print('  curva (media de las semillas, retorno / choques / velocidad): ' + ' | '.join(
            f"{e}: {np.mean([r['reward'] for r in rows if r['episode'] == e]):.2f} / "
            f"{np.mean([r['crash'] for r in rows if r['episode'] == e]):.0f} % / "
            f"{np.mean([r['speed'] for r in rows if r['episode'] == e]):.1f}" for e in episodes))
    final = [r for r in rows if r['episode'] is None or r['episode'] in final_episodes]
    seeds = sorted({r['seed'] for r in final})
    # primero la media de cada semilla (sobre sus copias) y después media y desviación entre semillas
    per_seed = {k: [np.mean([r[k] for r in final if r['seed'] == s]) for s in seeds]
                for k in ('reward', 'crash', 'speed', 'lane_change', 'slower')}
    label = 'modelo final' if all(r['episode'] is None for r in final) else f"copias {list(final_episodes)}"
    print(f"  {label}, {len(seeds)} semillas: retorno {np.mean(per_seed['reward']):.2f} ± "
          f"{np.std(per_seed['reward']):.2f} | choques {np.mean(per_seed['crash']):.1f} ± "
          f"{np.std(per_seed['crash']):.1f} % | velocidad {np.mean(per_seed['speed']):.2f} m/s | "
          f"cambio de carril {np.mean(per_seed['lane_change']):.1f} % | SLOWER {np.mean(per_seed['slower']):.1f} %")
    crashes = [c for r in final for c in r['crashes']]
    print(f"  {len(crashes)} choques en {len(final) * 100} episodios:")
    for kind, n in Counter(c['tipo'] for c in crashes).most_common():
        seen = sum(c['visto'] for c in crashes if c['tipo'] == kind)
        print(f"    {n:4d} ({100 * n / len(crashes):4.1f} %)  {kind}  | en la observación: {seen}/{n}")


def evaluate_config(section, curve=False, episodes_override=None, processes=8):
    config = load_config(section)
    jobs, final_episodes = [], {}
    for experiment in config['experimentos']:
        params, training = experiment_settings(config, experiment)
        name = experiment['exp_name']
        final_episodes[name] = episodes_override or training.get('evaluacion', config['evaluacion']).get('copias', [])
        for seed in training['semillas']:
            models = find_models(name, seed)
            if not models:
                print(f"¡Falta! {name}, semilla {seed}: no hay ningún modelo guardado")
            for episode, path in models.items():
                if curve or episode is None or episode in final_episodes[name]:
                    jobs.append((name, seed, episode, path, params.get('see_behind', False),
                                 params.get('vehicles_count', 5)))
    print(f"{section}: {len(jobs)} modelos, 100 episodios cada uno, {processes} a la vez", flush=True)
    with Pool(processes) as pool:
        results = pool.map(evaluate_model, jobs)

    os.makedirs("results/analisis", exist_ok=True)
    out_filename = f"results/analisis/{section}.json"
    with open(out_filename, 'w') as f:
        json.dump(results, f)
    for name in final_episodes:
        rows = [r for r in results if r['exp_name'] == name]
        if rows:
            print_report(name, rows, final_episodes[name])
    print(f"\nGuardado en {out_filename}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description="Evalúa (política voraz, 100 episodios) los modelos de una sección de configs/")
    parser.add_argument('seccion', nargs='?', default='dqn_final', help="sección de configs/ (por defecto dqn_final)")
    parser.add_argument('--curva', action='store_true', help="evaluar todas las copias, no solo la fase final")
    parser.add_argument('--copias', type=int, nargs='+', default=None,
                        help="episodios de las copias de la fase final (por defecto, los de la sección)")
    parser.add_argument('-p', '--procesos', type=int, default=8, help="modelos a la vez (por defecto 8)")
    args = parser.parse_args()
    evaluate_config(args.seccion, args.curva, args.copias, args.procesos)

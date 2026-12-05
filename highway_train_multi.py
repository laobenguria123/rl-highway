"""
    Lanza varios entrenamientos de golpe, como lunar_lander_train_multi.py de la práctica:
    set_experiments() devuelve una lista de diccionarios (un experimento cada uno, con solo
    lo que cambia) y cada experimento se repite con varias semillas.
    Para no tardar horas, los entrenamientos van en paralelo (varios procesos a la vez).
    Cada entrenamiento guarda su modelo, su .json y su figura (ver highway_train.py),
    y lo que imprimiría por pantalla va a results/logs/<experimento>_s<semilla>.txt.
"""
import os
os.environ["MPLBACKEND"] = "Agg"  # las figuras se guardan en archivo, sin abrir ventanas
import sys
import time
import multiprocessing
import torch
from tqdm import tqdm
from highway_train import train_dqn
from agents.dqn import PRACTICA_PARAMS


def set_experiments():
    """
    Un diccionario por experimento: 'exp_name' y los hiperparámetros que cambian respecto
    a los valores por defecto de DQNAgent (los que no aparecen, se quedan con su valor por defecto).
    Desde el 2026-12-01, los valores por defecto son los oficiales de HighwayEnv, con 1000 episodios.
    Opcional en cada experimento: 'total_episodes' y 'seeds', si no son los de train_multi.
    Lote actual (2026-12-04): las dos explicaciones de los choques, por separado. DQN (el método final),
    8000 episodios, semillas 0-2, cambiando UNA cosa cada vez respecto al DQN final
    ('oficial HighwayEnv 10000ep', gamma 0.8, que no se vuelve a entrenar; se compara con sus copias
    de los mismos episodios, 6000-8000, así los dos llevan el mismo entrenamiento):
      - 've detras': see_behind=True (ahora solo ve 10 m hacia atrás) -> ¿choca porque lo ve tarde?
      - 'gamma 0.9/0.95/0.99': el choque cuesta más (~10/20/100 frente a ~5) -> ¿choca porque le importa poco?
    Hipótesis en RESULTADOS.md (2026-12-04), escritas antes de lanzar.
    Van primero los que seguramente tardan más (gamma alto: si choca menos, los episodios son más largos).
    """
    # epsilon: llega al mínimo en el episodio 250, como en todos los lotes desde el 01-12
    run = {'total_episodes': 8000, 'epsilon_percentage': 250 / 8000, 'checkpoint_every': 1000}
    return [{'exp_name': 'gamma 0.99 8000ep', 'gamma': 0.99, **run},
            {'exp_name': 'gamma 0.95 8000ep', 'gamma': 0.95, **run},
            {'exp_name': 've detras 8000ep', 'see_behind': True, **run},
            {'exp_name': 'gamma 0.9 8000ep', 'gamma': 0.9, **run}]


def set_experiments_prudente():
    """
    Lote anterior (2026-12-02): el conductor prudente. DQN (el método final), gamma 0.8, castigo extra al
    chocar de 3 y 10 (wrapper CrashPenalty, solo al entrenar), 10000 episodios, semillas 0-2, como el
    DQN final: así se compara de verdad, con la fase final (copias 7000-10000) de los dos.
    El castigo 0 no se entrena: es 'oficial HighwayEnv 10000ep'.
    Hipótesis (escrita antes de lanzar): con castigo, menos choques y algo menos de velocidad. Lo
    interesante es si encuentra un punto intermedio (pocos choques yendo bastante más rápido que los
    20 m/s de 'siempre SLOWER') o si con 10 vuelve al óptimo prudente de frenar hasta 20 m/s.
    """
    run = {'total_episodes': 10000, 'epsilon_percentage': 250 / 10000, 'checkpoint_every': 1000}
    return [{'exp_name': f'prudente choque {penalty} 10000ep', 'crash_penalty': penalty, **run} for penalty in [3, 10]]


def set_experiments_barrido_gamma_carril():
    """
    Lote anterior (2026-12-01, noche): barrido gamma x penalización por cambiar de carril, con Dueling
    (el método elegido), 5000 episodios (en el ep 5000 el Dueling ya está cerca de su techo: 25.45 frente
    a ~25.7 al final) y semillas 0-2. Sustituye al barrido de 500 episodios con los hiperparámetros de la
    práctica (set_experiments_gamma_epsilon_min), que medía un agente a medio aprender.
    La casilla gamma 0.8 sin penalización no se entrena: son los 5000 primeros episodios del
    'Dueling DQN 10000ep' (mismo epsilon hasta el ep 250 y después el mínimo), su copia del ep 5000.
    Hipótesis (escritas antes de lanzar), medidas siempre con la recompensa original:
      - más penalización -> menos cambios de carril y menos choques (el 81 % de los choques es al
        cambiar de carril), quizá algo más lento porque adelanta menos;
      - gamma más alto -> el choque futuro pesa más y choca menos, pero con 0.99 puede volver a
        frenar hasta 20 m/s, como con los hiperparámetros de la práctica.
    """
    sweep = {'dueling': True, 'total_episodes': 5000, 'epsilon_percentage': 250 / 5000, 'checkpoint_every': 1000}
    experiments = []
    for gamma in [0.8, 0.9, 0.95, 0.99]:
        for penalty in [0, 0.05, 0.1]:
            if gamma == 0.8 and penalty == 0:
                continue  # ya está: Dueling DQN 10000ep, copia del ep 5000
            experiments.append({'exp_name': f'barrido gamma {gamma} carril {penalty}', 'gamma': gamma,
                                'lane_change_penalty': penalty, **sweep})
    return experiments


def set_experiments_double_dueling_10000ep():
    """
    Lote anterior (2026-12-01, tarde): Double + Dueling con 10000 episodios, semillas 0-2, igual que el
    lote de DQN y Dueling (set_experiments_10000ep). Comparado con Dueling, cambia una sola cosa (Double).
    Hipótesis (escrita antes de lanzar): Double + Dueling aprende pronto como Dueling y acaba en ~26 de
    retorno como los demás; Double solo cambia el sesgo de Q (negativo), no la conducción.
    """
    long_run = {'total_episodes': 10000, 'epsilon_percentage': 250 / 10000, 'checkpoint_every': 1000}
    experiments = [{'exp_name': 'Double Dueling DQN 10000ep', 'double_dqn': True, 'dueling': True, **long_run}]
    return experiments


def set_experiments_10000ep():
    """
    Lote anterior (2026-12-01, tarde): DQN y Dueling DQN con 10000 episodios, semillas 0-2, guardando
    una copia del modelo cada 1000 episodios (results/models/checkpoints/).
    Hipótesis (escrita antes de lanzar): con mucho más entrenamiento, Dueling aprende a anticipar los
    choques mejor que DQN (su Q cae más antes de un choque) y choca menos. Con 3000 episodios no se veía.
    Epsilon llega al mínimo en el episodio 250, como siempre: los 3000 primeros episodios deberían
    repetir exactamente los entrenamientos de 3000 que ya tenemos.
    Double DQN no entra: no se ha distinguido de DQN ni con 1000 ni con 3000 episodios.
    """
    long_run = {'total_episodes': 10000, 'epsilon_percentage': 250 / 10000, 'checkpoint_every': 1000}
    experiments = [{'exp_name': 'oficial HighwayEnv 10000ep', **long_run},
                   {'exp_name': 'Dueling DQN 10000ep', 'dueling': True, **long_run}]
    return experiments


def set_experiments_semillas_3000ep():
    """
    Lote anterior (tarde del 2026-12-01): semillas 3 y 4 de los tres métodos con 3000 episodios, para
    tener 5 semillas como en la comparación de 1000 y confirmar que Dueling es mejor (con 3 semillas:
    23.79 / 17 % frente a 22.15 / 26 % de DQN). Mismos exp_name que las semillas 0-2.
    """
    long_run = {'total_episodes': 3000, 'epsilon_percentage': 250 / 3000, 'seeds': (3, 4)}
    experiments = [{'exp_name': 'oficial HighwayEnv 3000ep', **long_run},
                   {'exp_name': 'Double DQN 3000ep', 'double_dqn': True, **long_run},
                   {'exp_name': 'Dueling DQN 3000ep', 'dueling': True, **long_run}]
    return experiments


def set_experiments_nocturno():
    """
    Lote anterior (noche del 2026-12-01): DQN, Double DQN y Dueling DQN con los hiperparámetros oficiales.
      1. 1000 episodios con 5 semillas (0-4): la comparación principal. Las semillas 0-2 de DQN
         ('oficial HighwayEnv', 29-11) y de Double DQN (01-12) ya están: solo se añaden las que faltan.
         Mismo exp_name que los ya entrenados, para que la web los agrupe juntos.
      2. 3000 episodios con 3 semillas: ¿mejoran entrenando mucho más? Epsilon llega al mínimo en el
         episodio 250, como con 1000 (epsilon_percentage = 250/3000), para que solo cambie la duración.
    Se ponen primero los largos: así el Pool no deja para el final un entrenamiento de 3000 episodios solo.
    """
    long_run = {'total_episodes': 3000, 'epsilon_percentage': 250 / 3000}
    experiments = [{'exp_name': 'oficial HighwayEnv 3000ep', **long_run},
                   {'exp_name': 'Double DQN 3000ep', 'double_dqn': True, **long_run},
                   {'exp_name': 'Dueling DQN 3000ep', 'dueling': True, **long_run},
                   {'exp_name': 'Dueling DQN', 'dueling': True, 'seeds': (0, 1, 2, 3, 4)},
                   {'exp_name': 'oficial HighwayEnv', 'seeds': (3, 4)},
                   {'exp_name': 'Double DQN', 'double_dqn': True, 'seeds': (3, 4)}]
    return experiments


def set_experiments_double():
    """
    Lote anterior (2026-12-01, 1000 episodios, semillas 0-2): Double DQN, que solo cambia cómo se calcula el objetivo y
    (ver DQNAgent.train_networks). Se compara con 'DQN oficial' = 'oficial HighwayEnv', ya entrenado.
    Hipótesis: el agente oficial choca un 19 %; si parte de eso viene de sobreestimar Q, Double DQN
    debería chocar menos. Lo medido el 01-12 (sesgo de Q pequeño, +0.12) hace esperar un efecto pequeño.
    """
    experiments = [{'exp_name': 'Double DQN', 'double_dqn': True}]
    return experiments


def set_experiments_dueling():
    """
    Lote preparado (2026-12-01): Dueling DQN, que solo cambia la red (ver DuelingQNetwork).
    Mismo objetivo que el DQN (sin Double), para ver el efecto de la red por separado.
    Hipótesis: el agente no ve venir los choques (medido el 01-12); con Dueling, V(s) se aprende con
    todas las transiciones y debería reconocer antes los estados peligrosos.
    """
    experiments = [{'exp_name': 'Dueling DQN', 'dueling': True}]
    return experiments


def set_experiments_recompensa():
    """
    Lote anterior (2026-12-01), guardado para poder repetirlo: rediseño de la recompensa,
    con el DQN base (hiperparámetros de la práctica: PRACTICA_PARAMS) y train_multi(total_episodes=500).
    'env_config' cambia la configuración del entorno de entrenamiento (ver highway_train.py);
    cada experimento cambia un solo peso de la recompensa de highway-fast-v0
    (por defecto: collision_reward -1, high_speed_reward 0.4, right_lane_reward 0.1, normalize_reward True).
    Por defecto, sobrevivir un paso a 20 m/s ya vale 0.67 e ir a 30 m/s solo añade 0.27: compensa frenar.
      - 'vel 0.8' y 'vel 1.5': más peso a la velocidad -> sobrevivir despacio vale 0.53 y 0.38.
      - 'sin normalizar': sobrevivir despacio vale 0; solo puntúan la velocidad y el carril (choque -1).
      - 'choque -3': castigar más el choque. Predicción contraintuitiva: con la normalización,
        sobrevivir despacio pasa a valer 0.86 y la velocidad solo 0.11 -> debería ir aún más lento.
    El DQN base (recompensa por defecto) no se repite: ya están sus 3 semillas y es reproducible.
    """
    experiments = [{'exp_name': 'recompensa vel 0.8', 'env_config': {'high_speed_reward': 0.8}},
                   {'exp_name': 'recompensa vel 1.5', 'env_config': {'high_speed_reward': 1.5}},
                   {'exp_name': 'recompensa sin normalizar', 'env_config': {'normalize_reward': False}},
                   {'exp_name': 'recompensa choque -3', 'env_config': {'collision_reward': -3}}]
    return [{**PRACTICA_PARAMS, **experiment} for experiment in experiments]


def set_experiments_2000ep():
    """
    Lote anterior (2026-11-29), guardado para poder repetirlo (con train_multi(total_episodes=2000)):
    los dos mejores del lote de redes grandes con 2000 episodios (en vez de 1000).
    ¿Mejoran con más episodios? ¿Y explorando durante más tiempo? Se separan las dos cosas:
      - epsilon_percentage 0.125: con 2000 episodios, epsilon llega al mínimo en el episodio 250,
        igual que en el lote de 1000 (0.25 x 1000). Así solo cambia el número de episodios.
      - 'explora mas': epsilon_percentage 0.25, epsilon llega al mínimo en el episodio 500.
        Comparándolo con '200x200 2000ep' se ve el efecto de explorar más tiempo.
    """
    oficial = {'hidden_layer_sizes': (256, 256), 'learning_rate': 0.0005,
               'replay_buffer_size': 15000, 'batch_size': 32,
               'gamma': 0.8, 'target_update_freq': 50}
    experiments = [{'exp_name': 'oficial HighwayEnv 2000ep', **oficial, 'epsilon_percentage': 0.125},
                   {'exp_name': 'red 200x200 gamma 0.8 2000ep',
                    'hidden_layer_sizes': (200, 200), 'gamma': 0.8, 'epsilon_percentage': 0.125},
                   {'exp_name': 'red 200x200 gamma 0.8 2000ep explora mas',
                    'hidden_layer_sizes': (200, 200), 'gamma': 0.8, 'epsilon_percentage': 0.25}]
    # se entrenaron con los valores por defecto de la práctica: se añaden para repetirlos igual
    return [{**PRACTICA_PARAMS, **experiment} for experiment in experiments]


def set_experiments_redes_grandes():
    """
    Lote anterior (2026-11-28, 1000 episodios), guardado para poder repetirlo:
      1. Configuración del ejemplo oficial de HighwayEnv para DQN (scripts/sb3_highway_dqn.py
         del repositorio Farama-Foundation/HighwayEnv): red [256, 256], lr 5e-4, memoria 15000,
         batch 32, gamma 0.8, copia de la red target cada 50 pasos.
         No se copian: learning_starts=200 (nuestro agente empieza a aprender en cuanto la memoria
         tiene un minilote), la exploración por defecto de SB3 (se mantiene la nuestra) ni los
         20000 pasos (se mantienen los 500 episodios, unos 10000-15000 pasos).
      2. Redes más grandes con gamma 0.8: ¿una red mayor aprovecha la velocidad de gamma 0.8
         sin chocar tanto? (comparar con 'gamma 0.8 eps_min 0.01' del barrido, que es (64, 64))
    """
    experiments = [{'exp_name': 'oficial HighwayEnv',
                    'hidden_layer_sizes': (256, 256), 'learning_rate': 0.0005,
                    'replay_buffer_size': 15000, 'batch_size': 32,
                    'gamma': 0.8, 'target_update_freq': 50},
                   {'exp_name': 'red 200x200 gamma 0.8', 'hidden_layer_sizes': (200, 200), 'gamma': 0.8},
                   {'exp_name': 'red 200x200x200 gamma 0.8', 'hidden_layer_sizes': (200, 200, 200), 'gamma': 0.8}]
    # se entrenaron con los valores por defecto de la práctica: se añaden para repetirlos igual
    return [{**PRACTICA_PARAMS, **experiment} for experiment in experiments]


def set_experiments_gamma_epsilon_min():
    """
    Lote anterior (2026-11-28), guardado para poder repetirlo: barrido gamma x epsilon_min,
    como el de alfa x gamma de la práctica (lunar_lander_train_opt.py y figura 4 de qlearning_II.pdf, pág. 9).
    La combinación gamma 0.99 / epsilon_min 0.01 es el DQN base.
    Para repetirlo, que set_experiments() devuelva set_experiments_gamma_epsilon_min().
    """
    gammas = [0.8, 0.9, 0.95, 0.99]
    epsilon_mins = [0.01, 0.05, 0.1]
    experiments = []
    for gamma in gammas:
        for epsilon_min in epsilon_mins:
            experiments.append({'exp_name': f'gamma {gamma} eps_min {epsilon_min}',
                                'gamma': gamma,
                                'epsilon_min': epsilon_min})
    # se entrenaron con los valores por defecto de la práctica: se añaden para repetirlos igual
    return [{**PRACTICA_PARAMS, **experiment} for experiment in experiments]


def run_experiment(job):
    """
    Un entrenamiento (un experimento con una semilla). Se ejecuta en un proceso aparte.
    """
    experiment, seed, total_episodes = job
    # cada proceso usa un solo núcleo: así varios entrenamientos a la vez no se quitan la CPU entre ellos
    torch.set_num_threads(1)
    # todo lo que no es un hiperparámetro del agente se quita de params
    params = {key: value for key, value in experiment.items()
              if key not in ('exp_name', 'total_episodes', 'seeds')}
    params['seed'] = seed
    # la barra de tqdm y los INLINE TEST de cada entrenamiento, a su propio archivo de log
    os.makedirs("results/logs", exist_ok=True)
    log_filename = f"results/logs/{experiment['exp_name'].replace(' ', '_')}_s{seed}.txt"
    start = time.time()
    with open(log_filename, "w", encoding="utf-8") as log:
        sys.stdout = log
        sys.stderr = log
        train_dqn(params=params, total_episodes_train=total_episodes,
                  exp_name=experiment['exp_name'], show_plot=False)
    return f"{experiment['exp_name']} (semilla {seed}): {(time.time() - start) / 60:.1f} min"


def train_multi(total_episodes=500, seeds=(0, 1, 2), processes=6):
    # 6 procesos: el portátil tiene 8 núcleos; se dejan 2 libres para poder seguir usándolo
    # todas las combinaciones experimento x semilla. Un experimento puede llevar sus propios
    # 'total_episodes' y 'seeds'; si no, se usan los de train_multi
    jobs = [(experiment, seed, experiment.get('total_episodes', total_episodes))
            for experiment in set_experiments()
            for seed in experiment.get('seeds', seeds)]
    print(f"{len(jobs)} entrenamientos, {processes} a la vez. El detalle de cada uno, en results/logs/")
    with multiprocessing.Pool(processes) as pool:
        # imap_unordered: va devolviendo cada entrenamiento según termina
        for message in tqdm(pool.imap_unordered(run_experiment, jobs), total=len(jobs),
                            desc='Entrenamientos', colour='green'):
            tqdm.write(f"Terminado: {message}")


if __name__ == "__main__":
    # en Windows, todo lo que lanza procesos tiene que ir dentro de este if
    # lote anterior: 1000 episodios (con gamma 0.8, unos 20000 pasos, como el ejemplo oficial de HighwayEnv)
    # lotes anteriores: barrido, recompensa -> 500 episodios; redes grandes -> 1000; 2000ep -> 2000
    # desde el 2026-12-01: 1000 episodios (unos 25000 pasos, del orden de los 20000 del ejemplo oficial)
    train_multi(total_episodes=1000)

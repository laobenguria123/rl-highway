# Aprendizaje por refuerzo en highway-fast-v0

Trabajo de Introducción a la Inteligencia Artificial (UMH, curso 2026/27).

Un agente aprende a conducir por una autopista de tres carriles con tráfico (`highway-fast-v0`, de [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)): tiene que ir rápido sin chocar. Se comparan varios métodos programados desde cero con PyTorch:

- **DQN**, con las variantes **Double DQN** y **Dueling DQN** (`agents/dqn.py`).
- **PPO** (`agents/ppo.py`).
- **Q-learning tabular** con el estado discretizado (`agents/qlearning.py`).
- **Baselines**: política aleatoria y política fija (siempre IDLE).

Como referencia, también se entrenan el DQN y el PPO de Stable-Baselines3 con la configuración oficial de HighwayEnv.

## Instalación

Python 3.12, en un entorno virtual nuevo:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` lleva las versiones exactas. Se ha entrenado solo con CPU (portátil de 8 núcleos y 16 GB de RAM). Si pip no encuentra `torch==2.15.0+cpu`, se instala desde el índice de PyTorch: `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`.

## Estructura

```
configs/             la configuración de todos los experimentos (YAML), repartida por tema
  dqn_final.yml        el DQN final y los hiperparámetros de la práctica (las bases)
  metodos.yml          DQN, Double, Dueling, PPO, Q-learning, baselines y Stable-Baselines3
  hiperparametros.yml  barridos de γ, minilote, tasa de aprendizaje, red objetivo...
  recompensa.yml       cambios en la recompensa
  observacion.yml      cambios en lo que ve el agente
agents/              los agentes: dqn.py, ppo.py, qlearning.py
highway_train.py     entrena los experimentos de una sección de configs/
highway_evaluate.py  evalúa los modelos guardados (política voraz, 100 episodios)
highway_test.py      ver conducir a un modelo en una ventana
highway_baselines.py baselines aleatorio, fijo y humano
highway_sb3.py       DQN y PPO de Stable-Baselines3, como referencia
plot_figuras.py      figuras de los resultados (results/figuras/)
plot_results_html.py página web con todos los entrenamientos
results/             resultados: entrenamientos, modelos, evaluaciones y figuras (ver results/README.md)
```

## Configuración de los experimentos

Ningún hiperparámetro está escrito en el código: todo está en los ficheros de `configs/`, repartidos por tema, con una sección por experimento o barrido. Un barrido parte de otra sección (`base`, puede estar en otro fichero) y solo escribe lo que cambia. Por ejemplo, el del tamaño del minilote (`configs/hiperparametros.yml`):

```yaml
batch:
  base: dqn_final

  entrenamiento:
    total_episodes: 8000

  experimentos:
    - {exp_name: batch 128 8000ep, batch_size: 128}
    - {exp_name: batch 64 8000ep, batch_size: 64}
    - {exp_name: batch 16 8000ep, batch_size: 16}

  evaluacion:
    copias: [6000, 7000, 8000]
```

Partes de una sección:

- `hiperparametros`: se pasan tal cual al agente.
- `entrenamiento`: número de episodios, episodio en el que ε llega al mínimo (`epsilon_min_episode`), cada cuántos episodios se guarda una copia del modelo y semillas.
- `experimentos`: un diccionario por experimento, con su nombre y lo que cambia. Puede cambiar también lo del entrenamiento.
- `evaluacion`: qué copias forman la "fase final" que se evalúa.

## Reproducir los experimentos

Todos los comandos se ejecutan desde la carpeta del repositorio. A los de entrenar y evaluar se les pasa el nombre de la sección (los scripts leen todos los ficheros de `configs/`). Cuántos entrenamientos van a la vez y cuántos episodios tiene el test son constantes al principio de `highway_train.py` y `highway_evaluate.py` (`PROCESOS`, `TEST_EPISODES`).

```
python highway_baselines.py                       # baselines aleatorio y fijo
python highway_train.py dqn_final                 # DQN final, 3 semillas
python highway_evaluate.py dqn_final              # evaluación de la fase final
python highway_train.py batch                    # un barrido (6 entrenamientos a la vez)
python highway_evaluate.py batch curva           # todas las copias, no solo la fase final
python highway_sb3.py sb3_dqn                     # DQN de Stable-Baselines3
python plot_figuras.py                            # figuras de los resultados
python plot_results_html.py                       # página con todos los entrenamientos
python highway_test.py oficial_HighwayEnv_10000ep # verlo conducir
```

Cada entrenamiento guarda en `results/`:

- el modelo final (`models/`) y sus copias intermedias (`models/checkpoints/`);
- un `.json` con todo lo medido durante el entrenamiento y el test final, y su figura (`train/`);
- el log (`logs/`).

La evaluación guarda sus resultados en `results/analisis/<sección>.json`. Las copias intermedias y los logs no se suben al repositorio (ocupan mucho): para repetir una evaluación hay que volver a entrenar.

**Semillas.** Cada entrenamiento fija las de NumPy y PyTorch con su semilla (`seed`). El tráfico de entrenamiento usa las semillas 1000 + `seed` y el de test, siempre las 0-99, las mismas para todos los métodos y baselines.

**Evaluación.** Siempre con la política voraz (ε = 0) y la recompensa original del entorno, aunque el agente se entrenara con otra.

**Tiempo.** En el portátil, un entrenamiento de 10 000 episodios tarda unas 3 h. Lo que cuesta es simular el entorno, no la red.

## Barridos

| Fichero | Sección | Qué se prueba |
|---|---|---|
| metodos | double_dueling_1000ep | DQN, Double DQN y Dueling DQN, 1000 episodios, 5 semillas |
| metodos | 3000ep | lo mismo con 3000 episodios |
| metodos | 10000ep | DQN, Dueling y Double + Dueling con 10 000 episodios |
| metodos | ppo | PPO propio |
| metodos | qlearning | Q-learning tabular (baseline del DQN) |
| metodos | sb3_dqn, sb3_ppo | DQN y PPO de Stable-Baselines3 |
| hiperparametros | redes_grandes | configuración oficial de HighwayEnv y redes más grandes |
| hiperparametros | 2000ep | más episodios y más exploración |
| hiperparametros | gamma | factor de descuento γ: 0,8 (DQN final), 0,85, 0,9, 0,95, 0,99 |
| hiperparametros | 20000ep | 20 000 episodios |
| hiperparametros | batch | tamaño del minilote |
| hiperparametros | learning_rate_target | tasa de aprendizaje y frecuencia de copia de la red objetivo |
| recompensa | recompensa | pesos de la recompensa |
| recompensa | carril | penalización por cambiar de carril |
| recompensa | choque | castigo extra al chocar |
| recompensa | gamma_velocidad | γ alto × más peso a la velocidad |
| observacion | ve_detras | ver los coches de detrás |
| observacion | 6_coches | más coches en la observación |

## Resultados

El DQN final (10 000 episodios, 3 semillas, fase final de las copias 7000-10 000 probada en 100 episodios) consigue un retorno de 25,73 ± 0,14 con un 15,8 % de episodios con choque, por delante de Dueling DQN y Double + Dueling DQN. El detalle de cada carpeta y de cada fichero de evaluación está en [`results/README.md`](results/README.md).

La memoria del trabajo se entrega aparte y no está en este repositorio.

## Uso de IA

Declarado en la memoria.

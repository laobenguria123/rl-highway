# Resultados

Todo lo que generan los scripts. Los ficheros de cada carpeta van juntos (no hay subcarpetas por
experimento) porque `highway_evaluate.py`, `highway_test.py` y `plot_figuras.py` los buscan por nombre.

## Carpetas

| Carpeta | Qué hay | Lo genera |
|---|---|---|
| `train/` | Un `.json` por entrenamiento (parámetros, curvas, test inline y test final de 100 episodios) y su `.png` | `highway_train.py`, `highway_sb3.py` |
| `models/` | Modelo final de cada entrenamiento: `.pt` (DQN y PPO), `.pkl` (Q-learning), `.zip` (SB3) | `highway_train.py`, `highway_sb3.py` |
| `analisis/` | Evaluación de las copias de la red guardadas durante el entrenamiento | `highway_evaluate.py` |
| `baselines/` | Política aleatoria y política fija (siempre IDLE) | `highway_baselines.py` |
| `figuras/` | Figuras de los resultados | `plot_figuras.py` |
| `highway_DQN_experiments.html` | Página con las curvas de todos los entrenamientos | `plot_results_html.py` |

No se suben (ver `.gitignore`), porque ocupan mucho y se regeneran al entrenar:
- `models/checkpoints/`: las copias de la red cada 1000 episodios, que son las que usa `highway_evaluate.py`;
- `logs/`: la salida por pantalla de cada entrenamiento.

Por eso, para repetir la evaluación hay que volver a entrenar. Los resultados de la evaluación sí
están en `analisis/`.

Nombre de los ficheros: `<fecha>_<hora>_<exp_name>_s<semilla>`. El `exp_name` es el de la sección
de `configs/` que lo entrenó, con `_` en lugar de espacios.

## Resultado final

En `analisis/10000ep.json`. Cada método se entrena con 10000 episodios y 3 semillas. Se prueban las
copias de los episodios 7000 a 10000 en los mismos 100 episodios (semillas de tráfico 0-99, política
voraz, recompensa original). Primero se hace la media de cada semilla y después la media ± desviación
entre las 3 semillas.

| Método | Retorno | Choques | Velocidad (m/s) |
|---|---|---|---|
| DQN (el final) | 25,73 ± 0,14 | 15,8 % | 28,12 |
| Dueling DQN | 25,61 ± 0,31 | 18,4 % | 28,27 |
| Double + Dueling DQN | 25,60 ± 0,65 | 19,1 % | 28,42 |

## Ficheros de `analisis/`

| Fichero | Experimentos | Sección de `configs/` |
|---|---|---|
| `10000ep.json` | DQN, Dueling y Double + Dueling, 10000 episodios | `10000ep` (metodos.yml) |
| `learning_rate_target.json` | Tasa de aprendizaje y copia de la red objetivo | `learning_rate_target` |
| `batch.json` | Tamaño del minilote | `batch` |
| `choque.json` | Castigo extra al chocar ("conductor prudente") | `choque` (recompensa.yml) |
| `20000ep_gamma085.json` | Doble de episodios y gamma 0,85 | `20000ep`, `gamma` |
| `ve_detras_gamma_8000ep.json` | Ver coches de detrás y barrido de gamma | `ve_detras`, `gamma` |
| `6_coches_8000ep.json` | Más coches en la observación | `6_coches` (observacion.yml) |
| `batch_qlearning_gamma_vel.json` | Minilote, Q-learning y gamma × peso de la velocidad | `batch`, `qlearning`, `gamma_velocidad` |
| `qlearning.json` | Q-learning tabular | `qlearning` |
| `ppo_265000_copias.json`, `ppo_trucos_265000_copias.json` | PPO propio, sin y con los trucos de SB3 | `ppo` |

Los ficheros más antiguos usan otros nombres de campo (`experimento`, `semilla`, `retorno`...) y los de
PPO son listas de números. `load_analysis()` en `plot_figuras.py` los lee todos igual.

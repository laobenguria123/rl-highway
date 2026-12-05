# Aprendizaje por refuerzo en highway-fast-v0

Trabajo de aprendizaje por refuerzo de Inteligencia Artificial (UMH, curso 2026/27).

Entrenamos un agente que conduce por una autopista de 3 carriles con tráfico ([HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv), entorno `highway-fast-v0`). En cada paso elige una de 5 acciones (cambiar al carril de la izquierda, mantenerse, cambiar al de la derecha, acelerar o frenar). La recompensa premia ir rápido y por el carril derecho; si choca, el episodio se acaba.

Usamos DQN implementado con PyTorch, siguiendo la estructura de la práctica de Q-learning II. También probamos Double DQN y Dueling DQN.

## Instalación

```
pip install -r requirements.txt
```

(Python 3.12, torch en versión CPU.)

## Uso

```
python ver_entorno.py              # ver el entorno con un agente aleatorio
python highway_baselines.py        # agentes de referencia (aleatorio y siempre la misma acción)
python highway_train.py            # entrenar un agente
python highway_train_multi.py      # varios entrenamientos en paralelo (experimentos en set_experiments())
python highway_test.py             # ver conducir un modelo guardado (pregunta cuál)
python highway_test.py -n 100 --sin-ventana   # test de 100 episodios sin ventana
```

## Archivos

- `agents/dqn.py`: el agente (DQN, Double DQN y Dueling DQN).
- `highway_train.py`, `highway_train_multi.py`: entrenamiento.
- `highway_test.py`: test de un modelo guardado.
- `highway_baselines.py`, `highway_human.py`: agentes de referencia (también conduciendo nosotros con el teclado).
- `highway_scenarios.py`: prueba en otros escenarios (merge y roundabout) sin reentrenar.
- `plot_*.py`: figuras.

## Resultados (por ahora)

Test de 100 episodios con la recompensa original del entorno, media de 3 semillas:

| Agente | Retorno | Choques | Velocidad media |
|---|---|---|---|
| Aleatorio | 8,0 | 96 % | – |
| Siempre frenar (SLOWER) | 21,2 | 1 % | 20 m/s |
| DQN, 10 000 episodios | 25,7 | 16 % | 28 m/s |

Con 10 000 episodios, DQN, Dueling y Double + Dueling acaban prácticamente igual, así que nos quedamos con DQN. El agente aprende a ir rápido aunque eso le cueste chocar de vez en cuando. Hemos intentado que fuera más prudente (castigando más los choques, subiendo γ o dejándole ver los coches que vienen por detrás), pero lo único que consigue es ir más despacio, no esquivar mejor.

El trabajo sigue en marcha.

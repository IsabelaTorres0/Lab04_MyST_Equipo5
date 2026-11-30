---
title: "Lab 04 · Recorrido del código"
subtitle: "Microestructuras y Sistemas de Trading · ITESO · Equipo 5"
author: "Isabela Torres · Andrea Santoyo"
lang: es
geometry: margin=2.2cm
fontsize: 11pt
---

## Flujo general

`python main.py` ejecuta todo en este orden. Cada etapa deja sus resultados en `artifacts/`.

1. **Datos** (`data.load_dataset`): lee el CSV de Canvas, ordena por tiempo, calcula las features y descarta 720 barras de calentamiento.
2. **EDA** (`plots.eda_pdf`): regímenes, distribución, autocorrelación y estacionariedad con el train del fold 4. Sale `btcusdt_eda.pdf`.
3. **Calibración** (`train.calibrate_sltp`): prueba horizontes y multiplicadores de SL/TP con el train del fold 1. Sale `calibration_sltp.csv`.
4. **Por cada fold**:
   - `data.split_fold` corta train/val/test y ajusta un normalizador con el train.
   - `data.feature_analysis` calcula la relación de cada variable con el retorno futuro (solo train).
   - Líneas base en prueba: aleatorio, siempre largo y siempre plano.
   - Búsqueda de hiperparámetros: 3 configuraciones de PPO y 3 de DQN (tasa de aprendizaje y costo de entrenamiento 1x o 3x) con semilla 0, elegidas por Sharpe en validación. Cada entrenamiento usa early stopping con validación.
   - Las configuraciones ganadoras se entrenan con semillas 1 y 2.
   - Prueba (se toca una sola vez), sensibilidad y ablación.
5. **Resúmenes**: `metrics_summary.csv` (por fold y agregado), dispersión entre semillas, sensibilidad, ablación, peores operaciones y correlación con BTC.

## `code/env.py` · el entorno

`TradingEnv` es la pieza central. Decisiones no evidentes:

* **Cuándo se decide y a qué precio se llena.** El agente ve la fila *t* (que solo usa información hasta el cierre de *t*) y la orden entra a `open[t+1]`. Esto se fija en `step` con `entry_idx = self.t + 1`.
* **Semi-Markov.** Si la acción abre posición, `step` recorre internamente las barras hasta el cierre y regresa una sola transición. `info["duration"]` lleva las barras que duró, y el entrenamiento lo usa para descontar con γ^duración.
* **Orden de revisión dentro de la barra.** Primero el stop y luego el take-profit. Si los dos se tocan y `stop_first=True`, gana el stop. Si la barra abre más allá del stop (gap), la salida es la apertura y no el stop, que sería un precio que nunca existió.
* **SL/TP causales.** `sl_pct` y `tp_pct` pueden ser arrays alineados con el DataFrame. En `train.sltp_arrays` valen *k*·σ₁₆₈·√24, y σ₁₆₈ solo usa retornos pasados. Se toma el valor de la barra de entrada.
* **Observación.** Son las features normalizadas de la barra *t* más dos variables del estado físico: retorno acumulado del capital y drawdown. Se recortan a ±10 para que el `Box` sea válido.
* **Fin del episodio.** `terminated` si el capital cae a la mitad (solo en entrenamiento) y `truncated` al final de la ventana.

## `code/reward.py` · la contribución

`trade_outcome` devuelve el retorno bruto, los costos y el neto como fracción del nocional. El costo de salida se cobra sobre el nocional de salida (`cost * exit/entry`), no sobre el de entrada. `trade_reward` es el retorno neto (o su logaritmo). El entorno lo importa de aquí, así que la contribución está definida en un solo lugar.

## `code/data.py` · features y normalización

* Todas las features usan `diff`, `rolling` o `ewm` hacia atrás. No hay ningún `shift` negativo. El test de causalidad lo verifica recalculando con datos truncados y alterando el futuro.
* `FEATURE_FAMILIES` agrupa las variables en momentum, volatilidad, tendencia, volumen y creencia. Así está definida la ablación.
* `Normalizer` usa mediana e IQR del train, que son robustos a las colas pesadas de BTC. En validación y prueba se aplica sin reajustar y se recorta a ±8.
* `sigma_h` no se normaliza porque se usa en unidades reales para fijar SL/TP.
* `feature_analysis` es el único lugar donde se mira el futuro (retorno a 24 h), y solo para medir relaciones dentro del train.

## `code/train.py` · SB3 con descuento semi-Markov

* **DQN.** `SemiMarkovReplayBuffer` guarda la duración de cada transición y regresa `discounts = γ^d` en cada muestra. El `train` de DQN en SB3 2.9 ya usa ese campo si existe, así que no hubo que tocar el algoritmo.
* **PPO.** `RolloutBuffer.add` no recibe los `infos`, entonces `DurationCallback` escribe la duración en el buffer en `_on_step`, que SB3 llama justo antes de agregar la transición. `SemiMarkovRolloutBuffer.compute_returns_and_advantage` es el GAE estándar con γ sustituido por γ^d en cada paso.
* La recompensa se multiplica por 100 con `TransformReward` solo durante el entrenamiento.
* **Costo de entrenamiento.** `cost_mult` en `PPO_GRID` y `DQN_GRID` multiplica el costo del entorno de entrenamiento (1x o 3x). Validación y prueba siempre usan 0.125%. Es un regularizador contra la sobreoperación y se elige como cualquier otro hiperparámetro.
* **Early stopping.** `ValidationEarlyStopping` evalúa la política determinista en validación cada 10 mil pasos, guarda una copia de los pesos con mejor Sharpe (`get_parameters`) y al final los restaura (`set_parameters`). El historial queda en `artifacts/early_stopping_validation.csv`.
* `run_policy` evalúa de forma determinista sobre todo el periodo, sin truncar y sin regla de ruina.

## `code/evaluate.py` · métricas

* `mark_to_market` reconstruye una curva horaria a partir de la bitácora: el capital es constante entre operaciones, se valúa al cierre dentro de una operación y en la barra de salida usa el P&L neto registrado. Todas las métricas salen de esta curva, no de los retornos por operación.
* Anualización con 8,760 horas. El Sortino usa la desviación de los retornos negativos. El Calmar es retorno anualizado sobre el máximo drawdown en valor absoluto.
* Los benchmarks cobran 0.125% al comprar y al vender. El S&P 500 diario se lleva a horario con el último cierre conocido.
* La rotación anual es el nocional operado (entrada más salida) entre el capital promedio, por año.

## `main.py` · reproducibilidad

* Semilla global 42 para `random`, NumPy y torch, y semillas 0, 1 y 2 para los agentes.
* `fit_cached` guarda cada modelo, su curva y su historial de validación en `artifacts/models/`, con fold, configuración, semilla y pasos en el nombre. Si existen, los carga, lo que permite volver a evaluar sin reentrenar. Con `python main.py --folds 1 3` y `--folds 2 4` en dos terminales se puede entrenar en paralelo y después correr `python main.py` para ensamblar todo.
* Las versiones de las librerías se escriben en `artifacts/run_metadata.json`.

## Pruebas (`tests/`)

| Prueba | Archivo | Qué verifica |
|---|---|---|
| 1 | `test_env.py::test_check_env_sin_advertencias` | `check_env` de Gymnasium y SB3 sin advertencias |
| 2 | `test_data.py::test_causalidad_*` | La observación en *i* no depende de datos posteriores |
| 3 | `test_env.py::test_operacion_de_referencia_take_profit` y otras | Take-profit, horizonte y ambigüedad calculados a mano |
| 4 | `test_env.py::test_identidad_contable` | Capital final = inicial + suma del P&L neto |

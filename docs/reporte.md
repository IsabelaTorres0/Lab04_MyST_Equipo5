---
title: "Laboratorio 04 · Agente de Reinforcement Learning para trading de BTCUSDT"
subtitle: "Microestructuras y Sistemas de Trading · ITESO · Equipo 5"
author: "Isabela Torres · Andrea Santoyo"
date: "Noviembre 2026"
lang: es
geometry: margin=2.2cm
fontsize: 10.5pt
---

## Resumen ejecutivo

Formulamos la operación de BTCUSDT horario como un problema de decisión secuencial semi-Markov en el marco de Powell. El agente decide estando plano si abre largo, corto o espera una hora, y un gestor de posiciones cierra cada operación por stop-loss, take-profit (ambos escalados por volatilidad) u horizonte de 24 horas. La contribución es terminal: el retorno neto de costos de 0.125% por lado. Entrenamos PPO y DQN de Stable-Baselines3 con un descuento $\gamma^{\tau}$ que respeta la duración real de cada transición, en un protocolo walk-forward de cuatro folds con tres semillas.

El resultado principal es negativo y lo sostenemos con cifras. Una primera versión sobreoperaba y sobreajustaba, y la corregimos con dos medidas elegidas en validación: early stopping por Sharpe de validación y un costo de transacción más alto solo durante el entrenamiento. La mejor versión, DQN, pierde en prueba 14.6% ± 8.4% en promedio entre folds (antes 27% ± 31%), con drawdown máximo de -23%. PPO pierde 47% ± 32%. Comprar y mantener BTC gana 64% y el S&P 500 17%. El retorno bruto por operación es prácticamente cero, así que lo que mide el resultado es el costo de operar sin ventaja: la mejor política es la que más se acerca a no operar. El simulador pasa sus controles: el agente aleatorio pierde, siempre plano queda en cero, la contabilidad cuadra y el resultado no depende del supuesto intrabarra ni de un retraso de una barra en los datos.

## 1. Datos y análisis exploratorio

Usamos el archivo horario de BTCUSDT publicado en Canvas (2017-08-17 a 2026-04-26). Descartamos las primeras 720 barras porque las ventanas largas (media de 720 horas) todavía no están completas, así que la serie útil empieza el 2017-09-16. Todo el EDA se calcula únicamente con el entrenamiento del fold 4 (hasta 2024-12-31), que es el más largo y no se traslapa con ningún periodo de prueba (`artifacts/btcusdt_eda.pdf`).

**Regímenes.** Identificamos seis regímenes en el entrenamiento (`artifacts/regimes.csv`):

| Régimen | Fechas | Retorno | Vol. anual | Máx. drawdown |
|---|---|---|---|---|
| Burbuja 2017 | 2017-09 a 2017-12 | +420% | 116% | -27% |
| Bajista 2018 | 2017-12 a 2018-12 | -82% | 106% | -83% |
| Recuperación y COVID | 2018-12 a 2020-03 | +100% | 79% | -70% |
| Alcista 2020-21 | 2020-04 a 2021-11 | +929% | 76% | -55% |
| Bajista 2022 (Luna/FTX) | 2021-11 a 2022-11 | -76% | 66% | -76% |
| Recuperación y ETF 2023-24 | 2022-11 a 2024-12 | +490% | 47% | -32% |

La volatilidad anualizada cae de más de 100% en 2017-2018 a 47% en 2023-2024. Esto importa para el diseño: un stop fijo en porcentaje significa cosas muy distintas en cada régimen.

**Distribución y autocorrelación.** Los retornos horarios tienen colas pesadas (curtosis entre 6 y 89 según el régimen). La autocorrelación de los retornos es prácticamente nula (-0.04 al primer rezago y dentro de las bandas después), mientras que la de los retornos absolutos es positiva y persiste más de una semana. Es decir, la dirección casi no es predecible con su propio pasado, pero la magnitud sí.

**Estacionariedad.** El log del precio no es estacionario (ADF p = 0.66, KPSS rechaza). Los retornos a 1 y 24 horas y la distancia a la media de 168 horas sí lo son (ADF p < 0.01, KPSS no rechaza). La volatilidad y el volumen estandarizado rechazan raíz unitaria con ADF pero KPSS también rechaza estacionariedad, lo que es consistente con memoria larga en la volatilidad. Por eso ninguna variable del estado está en niveles de precio.

## 2. Formulación como problema de decisión secuencial (Powell)

**Tiempo y episodio.** El tiempo es discreto en barras horarias $t$. Las decisiones solo ocurren cuando el agente está plano; si abre una posición, el siguiente instante de decisión es la barra en que se cierra. El índice de decisión $n$ corre sobre esos instantes y $\tau_n$ es la duración (en barras) de la transición $n$, que es 1 si el agente se queda plano. Esto es una formulación semi-Markov.

En entrenamiento un episodio es una ventana de 720 barras (30 días) con inicio uniforme dentro del train del fold. Termina antes (`terminated`) si el capital cae por debajo de 50% del inicial, y se trunca (`truncated`) al final de la ventana. En validación y prueba se corre un solo episodio sobre todo el periodo, sin regla de ruina. Lo que perdemos con esta elección: el agente no ve dependencias más largas que 30 días dentro de un episodio (por ejemplo, el arrastre de un mercado bajista de un año), y los episodios aleatorios se traslapan, así que no son independientes.

**Variable de estado** $S_n = (R_n, I_n, B_n)$:

* *Física (recursos)* $R_n = (x_n, p^{e}_n, h_n, W_n)$: posición $x_n \in \{-1, 0, 1\}$, precio de entrada $p^{e}_n$, tiempo en posición $h_n$ y capital $W_n$. Como solo se decide estando plano, en cada decisión $x_n = 0$, $h_n = 0$ y $p^e_n$ no está definido. Al agente le llegan $W_n / W_0 - 1$ y el drawdown $W_n / \max_{m\le n} W_m - 1$, que sí cambian entre decisiones.
* *Información* $I_n$: lo observado del mercado hasta el cierre de la barra $t_n$. Retornos logarítmicos a 1, 6, 24 y 168 horas, RSI(14), volatilidad realizada a 24 y 168 horas, rango alto-bajo de la barra, razón de volatilidades, distancia del precio a sus medias de 168 y 720 horas y volumen estandarizado a 168 horas.
* *Creencia* $B_n$: la volatilidad no se observa, se estima. Usamos la varianza EWMA tipo RiskMetrics, $\hat\sigma^2_t = \lambda \hat\sigma^2_{t-1} + (1-\lambda) r_t^2$ con $\lambda = 0.97$, y su error estándar aproximado $\hat\sigma_t / \sqrt{2 n_{ef}}$ con $n_{ef} = (1+\lambda)/(1-\lambda)$.

Todas las variables de $I_n$ y $B_n$ se normalizan con mediana y rango intercuartil calculados solo con el train de cada fold y se recortan a ±8.

**Variable de decisión** $x_n \in \mathcal{X} = \{0, 1, 2\}$: quedarse plano una barra, abrir largo o abrir corto, siempre con el 100% del capital y sin apalancamiento. No hay acciones inválidas porque el agente nunca decide con una posición abierta, y no hay acción explícita de cierre: el cierre lo ejecuta el gestor de posiciones.

**Información exógena** $W_{n+1}$: la trayectoria OHLC de las barras $t_n+1, \dots, t_n+\tau_n$. La entrada se ejecuta al precio de apertura de $t_n+1$.

**Función de transición** $S_{n+1} = S^M(S_n, x_n, W_{n+1})$. Si $x_n = 0$, $t_{n+1} = t_n + 1$ y el capital no cambia. Si $x_n \in \{1, 2\}$ con lado $s = \pm 1$, se fija $p^e = O_{t_n+1}$, $SL = p^e(1 - s\,k_{SL}\,\sigma_{t_n+1}\sqrt{H})$ y $TP = p^e(1 + s\,k_{TP}\,\sigma_{t_n+1}\sqrt{H})$, donde $\sigma$ es la volatilidad horaria de las 168 barras previas. La posición se cierra en la primera barra $j$ en que ocurre alguno de:

1. el bajo (largo) o alto (corto) toca el stop, con salida al stop o a la apertura si hubo gap;
2. el alto (largo) o bajo (corto) toca el take-profit;
3. se cumplen $H = 24$ barras, con salida al cierre de la barra $j$;
4. se acaban los datos (cierre forzado).

Si en la misma barra se tocan el stop y el take-profit, suponemos que el stop se ejecuta primero. Después $\tau_n = j - t_n$, $t_{n+1} = j$ y $W_{n+1} = W_n(1 + r^{neto}_n)$.

**Función de contribución.** Es terminal y se paga al cierre:

$$C(S_n, x_n, W_{n+1}) = r^{neto}_n = s\left(\frac{p^{s}}{p^{e}} - 1\right) - c\left(1 + \frac{p^{s}}{p^{e}}\right), \qquad c = 0.00125,$$

y $C = 0$ si el agente se queda plano. El segundo término son los costos de 0.125% sobre el nocional de entrada y de salida. Para el aprendizaje la recompensa se multiplica por 100, lo que no cambia la política óptima.

**Función objetivo.**

$$\max_{\pi} \; \mathbb{E}\left[ \sum_{n=0}^{N} \gamma^{\,t_n - t_0}\, C\big(S_n, X^{\pi}(S_n), W_{n+1}\big) \;\middle|\; S_0 \right], \qquad \gamma = 0.99,$$

el descuento depende del tiempo de calendario transcurrido y no del número de decisiones. Por eso, en la actualización de Bellman, el factor entre $S_n$ y $S_{n+1}$ es $\gamma^{\tau_n}$. Lo implementamos en SB3 con un `ReplayBuffer` que guarda la duración real de cada transición (DQN) y un `RolloutBuffer` cuyo GAE usa $\gamma^{\tau_n}$ (PPO).

## 3. Decisiones de diseño, alternativas y por qué las rechazamos

| Decisión | Elección | Alternativa considerada | Por qué la rechazamos |
|---|---|---|---|
| Momento de ejecución | Decide al cierre de *t*, llena en la apertura de *t+1* | Llenar al cierre de *t* | Usa un precio que ya se conoce al decidir, es look-ahead implícito |
| Espacio de acciones | Plano / largo / corto, solo estando plano | Decidir cada barra con acción de cierre | Deja de ser semi-Markov y obliga a penalizar acciones inválidas (otro hiperparámetro) |
| Horizonte | $H = 24$ horas | 12 y 48 horas | Con 12 h el retorno bruto medio por operación es de 0.0005, contra 0.0025 de costo ida y vuelta; con 48 h hay la mitad de decisiones (1,049 contra 2,040 en el train del fold 1) y el capital queda inmovilizado dos días |
| SL / TP | $1.0\,\sigma\sqrt{H}$ y $1.5\,\sigma\sqrt{H}$, $\sigma$ causal de 168 h | Fijos en 2% / 3% | En el train del fold 1 el fijo cierra 53% por stop y solo 14% por horizonte, con 1.7% de barras ambiguas y una proporción de stops que cambia más entre años. El escalado por volatilidad da 30% stop, 15% TP y 55% horizonte con ambigüedad casi nula (`calibration_sltp.csv`) |
| Contribución | Terminal: retorno neto al cierre | Por paso (mark-to-market cada barra) | Con descuento por paso el agente prefiere cerrar rápido y paga más costos; además dentro de la posición no hay decisión que premiar, así que la señal intermedia solo agrega ruido a la asignación de crédito |
| Tamaño | 100% del capital, sin apalancamiento | Tamaño variable | La recompensa en P&L bruto premia apalancarse; con tamaño fijo eso no es posible |
| Episodio | 720 barras con inicio aleatorio | Todo el train como un episodio | Un solo episodio de años da muy pocas actualizaciones por época y deja que el capital acumulado domine el estado |
| Información | Retornos, volatilidad, tendencia y volumen en escalas 1 h a 30 días | Precios en niveles o ventana de retornos crudos | El log del precio no es estacionario (ADF p = 0.66) y los retornos crudos no tienen autocorrelación; las variables de volatilidad tienen la mayor relación con la magnitud del movimiento futuro (Spearman 0.27 a 0.33 con el retorno absoluto a 24 h en el fold 1) |
| Ambigüedad intrabarra | El stop se ejecuta primero | Take-profit primero | Es el supuesto conservador; cuantificamos la diferencia en la sección de sensibilidad |
## 4. Entrenamiento

Validamos el entorno con `check_env` de Gymnasium y SB3 antes de entrenar (prueba 1). Usamos dos algoritmos de Stable-Baselines3 con red MLP de 64x64:

* **PPO** con `n_steps=1024`, `batch_size=256`, 5 épocas, coeficiente de entropía 0.01 y $\gamma = 0.99$, con nuestro `RolloutBuffer` semi-Markov.
* **DQN** con buffer de 50 mil transiciones, 2 mil pasos de calentamiento, ε lineal de 1 a 0.05 durante el 30% del entrenamiento y red objetivo cada mil pasos, con nuestro `ReplayBuffer` semi-Markov.

Cada modelo se entrena hasta 50 mil decisiones sobre el train de su fold: cuatro modelos independientes por algoritmo y semilla, uno por fold.

**Primera corrida y diagnóstico.** En una primera versión, sin las medidas de abajo, el agente sobreoperaba (PPO hacía unas 360 operaciones por año de prueba) y DQN mostraba sobreajuste claro: en el train llegaba a ganar 15% a 20% por episodio de 30 días y en prueba perdía 27% en promedio. Eso nos llevó a dos cambios, los dos decididos **solo con el conjunto de validación**:

1. **Early stopping por validación.** Cada 10 mil pasos evaluamos la política determinista en validación y conservamos los pesos con mejor Sharpe de validación (`ValidationEarlyStopping` en `train.py`). En 70% de las corridas de PPO y 75% de las de DQN el mejor checkpoint **no** fue el último. En promedio, el Sharpe de validación del mejor checkpoint de DQN es 0.36 y el del último es -0.52 (`early_stopping_validation.csv`): seguir entrenando empeora fuera de muestra, que es la definición de sobreajuste.
2. **Costo de entrenamiento como hiperparámetro.** Entrenar con un costo mayor al real (1x o 3x, es decir 0.125% o 0.375% por lado) es una forma de regularizar contra la sobreoperación. En validación y prueba siempre se usa el costo real. Introduce un hiperparámetro, así que lo elegimos en validación igual que la tasa de aprendizaje.

**Búsqueda de hiperparámetros** (`validation_results_fold_k.csv`). En cada fold, con semilla 0, entrenamos tres configuraciones de PPO (lr 3e-4 con costo 1x, lr 3e-4 con 3x, lr 1e-4 con 3x) y tres de DQN (lr 1e-4 con 1x, lr 1e-4 con 3x, lr 5e-4 con 3x), y elegimos por Sharpe en validación. Con lr 1e-4, pasar de costo 1x a 3x baja las operaciones de DQN en validación de entre 108 y 214 a entre 11 y 53. Validación eligió costo 3x para DQN en los folds 2 a 4 y para PPO en los folds 2 y 3. Con los hiperparámetros congelados entrenamos las semillas 1 y 2, y solo después evaluamos en prueba.

![Curvas de entrenamiento del fold 2](../artifacts/training_curves_fold_2.png){width=85%}

## 5. Resultados en prueba

**Líneas base** (`baselines_test.csv`, con costos). Siempre plano termina exactamente en el capital inicial. El agente aleatorio pierde en promedio 65%, 71%, 70% y 15% en los folds 1 a 4, y siempre largo pierde entre 30% y 77%. Que el aleatorio pierda de forma consistente indica que el simulador no regala dinero.

**Métricas agregadas** (`metrics_summary.csv`, media ± desviación estándar entre los 4 folds de prueba; para cada fold usamos la semilla mediana):

| Métrica | PPO | DQN | BTC comprar y mantener | S&P 500 |
|---|---|---|---|---|
| Retorno total | -47.1% ± 32.0% | -14.6% ± 8.4% | +64.4% ± 86.0% | +17.0% ± 9.0% |
| Retorno anualizado | -48.6% ± 31.1% | -19.8% ± 9.8% | +58.6% ± 92.9% | +20.5% ± 3.6% |
| Sharpe | -1.67 ± 1.40 | -1.15 ± 0.60 | 0.93 ± 1.38 | 1.38 ± 0.38 |
| Máx. drawdown | -59.1% ± 21.2% | -23.2% ± 12.0% | -31.1% ± 6.4% | -11.7% ± 4.9% |
| Hit rate | 43.2% ± 4.4% | 36.2% ± 24.6% | | |
| Operaciones por fold | 349 ± 158 | 72 ± 73 | 1 | 1 |
| Alfa total vs BTC | -111.5% ± 108% | -79.0% ± 83% | | |
| Alfa total vs S&P 500 | -64.1% ± 40.2% | -31.6% ± 12.9% | | |

El CSV también trae Sortino, Calmar, volatilidad, duración promedio (unas 17 a 19 horas) y rotación anual (unas 865 veces el capital en PPO y 177 en DQN).

**Por fold.**

| Fold (prueba) | PPO | DQN | BTC | S&P 500 |
|---|---|---|---|---|
| 1 (2023) | -73.1% | -12.4% | +155.5% | +24.1% |
| 2 (2024) | -50.5% | -10.3% | +120.0% | +23.2% |
| 3 (2025) | -63.7% | -27.0% | -7.3% | +16.2% |
| 4 (ene-abr 2026) | -1.2% | -8.7% | -10.7% | +4.5% |

Frente a la primera corrida, DQN pasó de -27.4% ± 31.1% a -14.6% ± 8.4%, operó menos de la mitad (72 contra 170 operaciones por fold) y su drawdown máximo bajó de -39% a -23%, por debajo del de BTC. PPO casi no cambió (-52% a -47%). Ninguno de los dos supera a los benchmarks.

**Dispersión entre semillas** (`seed_dispersion.csv`). En PPO las semillas coinciden en los folds 1 a 3, así que la pérdida es sistemática. En el fold 4 van de -25.0% a +6.6%. De las 24 combinaciones de algoritmo, fold y semilla, solo 2 terminan con ganancia. En el fold 2, una semilla de DQN opera 3 veces en todo 2024 y otra 89: con costo 3x, DQN converge a una política casi siempre plana.

![Fold 2 (2024): estrategia contra benchmarks](../artifacts/equity_curves_test_fold_2.png){width=90%}

**Por qué pierde.** El retorno bruto medio por operación del PPO es de -0.01%, +0.10%, +0.03% y +0.27% en los folds 1 a 4, contra 0.25% de costo ida y vuelta. Sin ventaja bruta, cientos de operaciones al año se comen el capital. Las salidas se reparten de forma muy parecida en los cuatro folds (54% a 57% por horizonte, 25% a 27% por stop, 16% a 20% por take-profit), prácticamente la mezcla de las entradas sistemáticas de la calibración: el agente casi no selecciona entradas. La mejora de DQN no viene de encontrar ventaja sino de **operar menos**: se acerca a la línea base de siempre plano, que es lo óptimo cuando no hay ventaja.

**Variación entre folds.** El fold más débil frente al benchmark es el 1 (2023): BTC subió 155% y el agente quedó muy por debajo. El fold 3 (2025) es el peor en términos absolutos para DQN (-27%), en un año lateral con caídas fuertes en marzo y noviembre (ahí ocurren las tres peores operaciones). El fold 4 es el más benigno porque dura cuatro meses (menos operaciones y menos costos) y BTC cayó, mientras PPO tenía solo 33% de largos.

## 6. Análisis de operaciones

**Las tres operaciones con mayor pérdida** (`worst_trades.csv`, PPO, en % del capital). Las tres son del fold 3 (2025), largas y salen por stop:

| # | Entrada | Precio entrada | Salida | Precio salida | Duración | Neto |
|---|---|---|---|---|---|---|
| 1 | 2025-03-06 06:00 | 92,738.0 | 2025-03-06 17:00 | 88,150.9 | 12 h | -5.19% |
| 2 | 2025-03-03 23:00 | 86,651.0 | 2025-03-04 02:00 | 82,551.5 | 4 h | -4.98% |
| 3 | 2025-11-30 22:00 | 91,174.2 | 2025-12-01 01:00 | 87,000.0 | 3 h | -4.82% |

* **Operación 1.** Al decidir, BTC llevaba +6.2% en 24 horas y +7.7% en la semana, con RSI alto (0.45 en nuestra escala) y el precio 7% arriba de su media de 168 horas, en una hora tranquila (razón de volatilidades -0.45). El agente compró después del rally de inicios de marzo de 2025, y el precio regresó 5% en el día. Es perseguir un movimiento ya extendido.
* **Operación 2.** Compra después de una caída de 8.4% en 24 horas, con volatilidad de corto plazo alta (razón de volatilidades +0.39). El precio siguió cayendo y tocó el stop en 4 horas. Es comprar una caída que no había terminado.
* **Operación 3.** El caso más interesante. La volatilidad era muy baja (0.2% por hora en 24 h, razón de volatilidades -0.70), así que el stop calibrado quedó a solo 2.2% (89,186). La barra de la medianoche del 1 de diciembre **abrió** en 87,000, debajo del stop, y la salida se ejecutó a la apertura: perdió 4.8%, más del doble del stop. Es riesgo de gap, que el stop no protege.

Qué cambiaríamos: en la representación del estado, separar mejor corto y mediano plazo (las dos primeras se tomaron a favor del movimiento de las últimas 24 horas, justo antes de una reversión). En la gestión de riesgo, poner un piso al ancho del stop: un stop proporcional a una volatilidad muy baja es frágil ante gaps. En la recompensa, una penalización por la volatilidad realizada durante la operación haría menos atractivas estas entradas.

**Periodo de mayor drawdown** (`max_drawdown_fold_k.png`). En los folds 1 a 3 el mayor drawdown de PPO no es un evento: es una erosión continua durante casi todo el año, con entradas frecuentes y salidas por horizonte con resultados pequeños de ambos signos. El costo acumulado explica la mayor parte.

![Mayor drawdown del fold 3](../artifacts/max_drawdown_fold_3.png){width=85%}

**Correlación con BTC** (`correlation_agent_btc.csv`). La correlación horaria entre los retornos del agente (PPO) y los de BTC es 0.32, 0.40, 0.21 y -0.55 en los folds 1 a 4, y sigue el sesgo direccional: 63%, 76%, 62% y 33% de las operaciones son largas. En 2024 (correlación 0.40, 76% largos) el agente es en buena parte una **posición larga filtrada**: toma exposición a BTC con huecos, y pagando costos. Por eso gana algo en marzo de 2024 cuando BTC sube y lo devuelve después. En 2026 se invierte: sesgo corto y correlación negativa en un mercado que cayó. Lo que cambia entre folds es el sesgo, no una habilidad para elegir momentos.

## 7. Sensibilidad: resolución intrabarra y retraso de una barra

**Intrabarra.** Con SL y TP escalados por volatilidad, ninguna operación de prueba tocó stop y take-profit en la misma barra (0% de ambigüedad en los 24 modelos), así que el resultado es idéntico con "stop primero" y "take-profit primero". El TP queda a $1.5\,\sigma\sqrt{24}$ de la entrada, unas 7 desviaciones horarias. En la calibración, el diseño alternativo de 2% / 3% fijo tenía 1.7% de operaciones ambiguas en el train, y ahí el resultado sí habría dependido del supuesto. La operación 3 muestra que el riesgo relevante con nuestro diseño no es la ambigüedad sino el gap.

**Retraso de una barra** (`sensitivity_intrabar_delay.csv`). Cuando el agente recibe en *t* las variables de *t-1*, el retorno medio de PPO pasa de -49.3% a -51.3% (Sharpe de -1.90 a -1.96). El de DQN pasa de -15.7% a -9.9%, con una desviación del cambio (±10.5 puntos) mayor que el cambio mismo. Retrasar la información no empeora de forma clara al agente: la política no explota información fresca de la última hora, porque no hay una ventaja de alta frecuencia que perder.

## 8. Ablación y segundo algoritmo

Quitamos cada familia de variables, reentrenamos PPO con la configuración elegida (con early stopping) y evaluamos en **validación** para no tocar prueba (`ablation.csv`, `ablation.png`). Sharpe de validación, media ± desviación entre folds:

| Sin la familia | Sharpe val. | Retorno val. |
|---|---|---|
| Ninguna (completo) | -0.85 ± 0.60 | -34.5% |
| Momentum | -1.61 ± 0.79 | -53.7% |
| Volatilidad | -1.49 ± 0.67 | -53.3% |
| Tendencia | -0.97 ± 0.21 | -42.3% |
| Creencia (volatilidad EWMA) | -0.74 ± 0.76 | -34.6% |
| Volumen | -0.72 ± 0.52 | -32.1% |

Quitar momentum o volatilidad empeora el Sharpe en unos 0.6 a 0.8. Quitar tendencia lo empeora poco y quitar creencia o volumen no lo cambia. La volatilidad es la familia con relación más clara con la magnitud del movimiento futuro (Spearman de 0.28 a 0.32 con el retorno absoluto a 24 h), y momentum ayuda pese a su relación débil con la dirección, probablemente en interacción con la volatilidad. Con desviaciones entre folds de 0.5 a 0.8, estas diferencias son indicativas y no concluyentes. Además, en nuestra primera corrida sin early stopping el orden era distinto, lo que confirma su fragilidad. Una nota honesta: `vol_ewm_se` es un múltiplo fijo de `vol_ewm`, así que la segunda variable de creencia es redundante. Una medida de incertidumbre que varíe en el tiempo sería mejor.

**Segundo algoritmo.** DQN supera a PPO en retorno, drawdown y consistencia en tres de cuatro folds (en el fold 4 PPO pierde menos: -1.2% contra -8.7%). Su desviación entre folds es cuatro veces menor. Nuestra lectura es que el replay buffer, junto con el costo 3x, le permite aprender que el valor de quedarse plano es mayor que el de una entrada promedio, mientras PPO, que explora por entropía, sigue muestreando entradas. Ninguno encuentra ventaja después de costos.

## 9. Análisis de fallas de producción

**Supuestos de ejecución.** El simulador llena toda la orden a la apertura de la barra siguiente, con 0.125% de costo y sin impacto de mercado. Para 100 mil dólares en BTCUSDT es razonable, porque la profundidad del libro de Binance suele cubrir ese monto en el primer nivel. Para millones habría que caminar el libro y el precio promedio sería peor que la apertura, que además es el momento con más competencia por liquidez. Los stops se llenan al nivel exacto o a la apertura si hay gap. En la realidad, un stop se convierte en orden de mercado y en una caída rápida se llena peor, como sugiere la operación 3.

**Latencia.** Con 2 segundos de inferencia todavía se puede llenar cerca de la apertura: en condiciones normales BTC se mueve unos pocos puntos base en 2 segundos, poco frente a los 25 de costo ida y vuelta. Si la fuente de datos se retrasa una barra completa, el agente decide con información de hace una hora. En nuestro experimento eso cambia el resultado en promedio -2 puntos para PPO y +6 para DQN. El efecto es chico porque la política no tiene ventaja que perder. Una estrategia con ventaja real sí sería sensible a este retraso.

**Capacidad y saturación.** No hay ventaja que saturar. Si la hubiera, con señales de indicadores públicos de barras horarias, 50 fondos con la misma estrategia mandarían órdenes en la misma dirección a la misma apertura, moverían el precio en contra y la ventaja desaparecería. Del otro lado de nuestras operaciones están formadores de mercado que cobran el spread y participantes con otra información u horizonte. Nadie opera con nosotros para perder: si ganáramos de forma sistemática, alguien más informado o más rápido estaría perdiendo, y eso no es estable.

**Cambio de régimen.** Los periodos de prueba (2023-2026) tienen volatilidad anual entre 40% y 55%. Un año como 2018 (volatilidad mayor a 100% y caída de 80%) ajustaría los niveles de SL/TP solos porque escalan con σ, pero las variables de volatilidad normalizadas saldrían del rango de los últimos años y quedarían recortadas en ±8, y el sesgo largo de 62% a 76% de los folds 1 a 3 sería castigado. Un 2022 (caída sostenida con colapsos como Luna y FTX) tendría el mismo efecto sobre el sesgo largo, más gaps como el de la operación 3. Un régimen nuevo de volatilidad muy baja haría que casi todas las operaciones cerraran por horizonte con movimientos menores al costo, y los stops estrechos quedarían expuestos a gaps. Las variables que más se degradarían son las de nivel de volatilidad y volumen, que son las menos estacionarias (KPSS rechaza en ambas).

**Advertencia de interpretación.** El simulador modela la política y supone que el resto del sistema es gratuito, instantáneo y perfecto: llenado completo a la apertura, sin impacto, sin caídas de conexión, sin funding de perpetuos y sin restricciones de margen. Los experimentos de esta sección indican que, para esta política, esa distancia es pequeña frente a la pérdida por costos, así que el resultado negativo no es un artefacto del simulador. Si la política hubiera ganado, la distancia sí importaría y habría que estimarla antes de creerle.

## 10. Respuestas a las preguntas de análisis

1. **Regímenes.** Seis, en la sección 1: burbuja 2017 (vol 116%, +420%), bajista 2018 (vol 106%, -82%, drawdown -83%), recuperación y COVID (vol 79%, drawdown -70%), alcista 2020-21 (+929%), bajista 2022 (-76%) y recuperación con ETF 2023-24 (vol 47%, +490%).
2. **Contenido del estado de información.** Los retornos horarios casi no tienen autocorrelación, pero su valor absoluto sí, por semanas. El log del precio no es estacionario y retornos, distancias a medias y volatilidades sí (ADF p < 0.01). Por eso el estado usa transformaciones estacionarias en varias escalas y tiene peso en volatilidad. Rechazamos el precio en niveles y una ventana de retornos crudos.
3. **Contribución terminal.** Elegimos terminal. Una contribución por paso con descuento hace que una pérdida latente pese más que una ganancia que llega después, e induce a cerrar rápido y pagar más costos. Además, durante la posición no hay decisión que asignar, así que la señal intermedia solo agrega varianza.
4. **Variación entre folds.** PPO pierde de forma sistemática en los folds 1 a 3 (-51% a -73%). DQN pierde entre 9% y 27% en todos. El fold más débil frente al benchmark es 2023 (BTC +155%), y en términos absolutos 2025, con dos caídas fuertes y gaps.
5. **¿Supera a los benchmarks?** No. Pierde contra el S&P 500 en los 8 casos de algoritmo y fold, y contra BTC en 6 de 8 (solo gana en el fold 4, cuando BTC cayó). Lo que mide el resultado es el costo de operar sin ventaja: el retorno bruto por operación es casi cero. La mejor versión (DQN con costo 3x y early stopping) pierde menos porque se acerca a no operar.
6. **Sensibilidad.** Al supuesto intrabarra, nula con nuestro diseño (0% de barras ambiguas). Al retraso de una barra, pequeña y de signo mixto (-2 puntos PPO, +6 DQN), lo que confirma que no hay una señal de alta frecuencia que proteger.
7. **Ablación y segundo algoritmo.** Momentum y volatilidad aportan (quitarlas baja el Sharpe de validación en 0.6 a 0.8). Tendencia, volumen y creencia aportan poco o nada. DQN es más estable que PPO y pierde menos en 3 de 4 folds, porque opera menos.

## 11. Limitaciones y siguientes pasos

* 50 mil pasos por modelo y 6 configuraciones por fold son poco por tiempo de cómputo. Una búsqueda más amplia del costo de entrenamiento (entre 1x y 5x) es lo primero que probaríamos.
* Poner un piso al ancho del stop para limitar el riesgo de gap en regímenes de volatilidad baja.
* La política solo decide cuándo entrar y en qué dirección. Dejarle elegir horizonte o tamaño le daría más formas de no perder, a cambio de más hiperparámetros.
* La variable de incertidumbre de la creencia es redundante.

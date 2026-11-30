---
title: "Agente de RL para trading de BTCUSDT"
subtitle: "Laboratorio 04 · Microestructuras y Sistemas de Trading · Equipo 5"
author: "Isabela Torres · Andrea Santoyo"
date: "ITESO · Noviembre 2026"
lang: es
aspectratio: 169
theme: metropolis
fontsize: 10pt
---

# Cómo planteamos el problema (Powell)

:::::: columns
::: {.column width="50%"}
**Estado**

- Físico: posición, precio de entrada, tiempo en posición y capital
- Información: retornos, volatilidad, tendencia y volumen
- Creencia: volatilidad estimada con EWMA

**Decisión**

- Quedarse fuera, comprar o vender en corto
- Solo se decide cuando no hay posición abierta
:::
::: {.column width="50%"}
**Exógena**: los precios de las siguientes barras

**Transición**: la operación cierra por stop, take-profit o a las 24 h

**Contribución**: retorno neto al cerrar, con 0.125% por lado

**Objetivo**: maximizar la suma descontada de contribuciones, con $\gamma^{\tau}$ según cuánto duró cada operación
:::
::::::

# Los datos

![](../artifacts/btcusdt_eda.pdf){height=62%}

- Encontramos seis regímenes; la volatilidad anual baja de 116% (2017) a 47% (2023-24)
- La dirección del precio casi no se puede predecir, pero el tamaño del movimiento sí

# Qué ve el agente

:::::: columns
::: {.column width="50%"}
\small

| Variables | Relación con el movimiento a 24 h* |
|---|---|
| Volatilidad | 0.28 a 0.32 |
| Momentum | casi 0 |
| Tendencia | casi 0 |

\footnotesize *Spearman con el tamaño del movimiento

\normalsize
:::
::: {.column width="50%"}
- Usamos retornos y volatilidades, no precios, porque el precio no es estacionario (ADF p = 0.66)
- Normalizamos solo con datos de entrenamiento de cada fold
:::
::::::

# El entorno

- El agente decide al cierre de la hora y entra a la apertura de la siguiente
- Si abre una operación, el entorno la sigue hasta que cierra y regresa cuántas horas duró
- Si en una misma barra se tocan el stop y el take-profit, gana el stop
- Ajustamos los buffers de SB3 para descontar con $\gamma^{\tau}$
- Cada episodio es una ventana de 30 días

# Stop-loss, take-profit y horizonte

\small

| Diseño | Stop | TP | Horizonte | Barras ambiguas |
|---|---|---|---|---|
| **Elegido**: según volatilidad, 24 h | 30% | 15% | 55% | ~0% |
| Fijo 2% / 3%, 24 h | 53% | 33% | 14% | 1.7% |
| Según volatilidad, 12 h | 29% | 14% | 58% | 0.2% |

\normalsize

- Un stop fijo de 2% no significa lo mismo en 2018 que en 2024
- Con 12 h la ganancia bruta promedio no alcanza a cubrir el costo

# La recompensa

- Se paga al cerrar la operación: el retorno neto después de costos
- Si el agente no opera, recibe 0
- Descartamos pagar en cada hora porque empuja a cerrar rápido y a pagar más comisiones
- Sin apalancamiento, para que no gane por tomar más riesgo

# Entrenamiento y validación

:::::: columns
::: {.column width="45%"}
- 4 folds, 3 semillas, PPO y DQN
- La primera versión sobreajustaba: DQN ganaba en entrenamiento y perdía en prueba
- Lo corregimos con validación:
  - nos quedamos con el mejor checkpoint
  - entrenamos con un costo 3 veces mayor
:::
::: {.column width="55%"}
\small

| DQN en prueba | Antes | Después |
|---|---|---|
| Retorno | -27% | -15% |
| Desviación entre folds | 31% | 8% |
| Operaciones por fold | 170 | 72 |
| Drawdown máximo | -39% | -23% |

\normalsize
:::
::::::

# Revisamos que el simulador funcione

\small

| Política (prueba, con costos) | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|
| Aleatoria | -65% | -71% | -70% | -15% |
| Siempre comprado | -30% | -52% | -77% | -34% |
| Nunca opera | 0% | 0% | 0% | 0% |

\normalsize

- Si la política aleatoria ganara, el simulador tendría un error
- Las 8 pruebas pasan: `check_env`, causalidad, operación calculada a mano y cuadre contable

# Resultados en prueba

\small

| | PPO | DQN | BTC comprar y mantener | S&P 500 |
|---|---|---|---|---|
| Retorno | -47% | -15% | +64% | +17% |
| Sharpe | -1.67 | -1.15 | 0.93 | 1.38 |
| Drawdown máximo | -59% | -23% | -31% | -12% |
| Operaciones por fold | 349 | 72 | 1 | 1 |

\normalsize

- Promedios de los 4 folds
- Ninguno de los dos agentes le gana a los benchmarks

# 2024: agentes contra benchmarks

![](../artifacts/equity_curves_test_fold_2.png){height=70%}

DQN casi no opera: una de sus semillas hizo 3 operaciones en todo el año

# Por qué pierde

- En promedio cada operación gana casi 0% antes de costos, y cuesta 0.25%
- PPO hace unas 350 operaciones al año
- DQN pierde menos porque opera menos
- Cuando no hay ventaja, lo mejor es acercarse a no operar

# Las peores operaciones

:::::: columns
::: {.column width="55%"}
![](../artifacts/max_drawdown_fold_3.png){width=100%}
:::
::: {.column width="45%"}
\small

Las tres son de 2025 y cerraron por stop

1. Compró después de subir 6% en un día
2. Compró en plena caída de 8%
3. El stop estaba a 2.2%, pero el precio abrió 4.6% abajo y perdió 4.8%

Cambiaríamos: un ancho mínimo para el stop
:::
::::::

# Pruebas de sensibilidad

\small

| Prueba | PPO | DQN |
|---|---|---|
| Resultado base | -49% | -16% |
| Datos con una hora de retraso | -51% | -10% |
| Take-profit antes que stop | sin cambio | sin cambio |

\normalsize

- El retraso casi no cambia nada porque no hay una señal que perder
- Al quitar volatilidad o momentum el resultado empeora; las demás variables aportan poco

# Riesgos en la vida real y conclusión

:::::: columns
::: {.column width="50%"}
\small

- **Ejecución**: con montos grandes no se llena al precio de apertura
- **Latencia**: 2 segundos no cambian nada frente al costo
- **Competencia**: si 50 fondos hicieran lo mismo, cualquier ventaja desaparecería
- **Otro régimen**: un año como 2018 o 2022 castigaría el sesgo comprador
:::
::: {.column width="50%"}
\small

**Conclusión**

El entorno funciona y lo verificamos. Al corregir el sobreajuste la pérdida bajó a la mitad, pero el agente no encontró una ventaja que pague los costos.
:::
::::::

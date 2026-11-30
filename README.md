# Lab04_MyST_Equipo5 · Agente de RL para trading de BTCUSDT

Microestructuras y Sistemas de Trading · ITESO

**Integrantes:** Isabela Torres · Andrea Santoyo

**Nivel de alcance:** formulación semi-Markov completa en el marco de Powell, entorno Gymnasium con gestor de posiciones (SL/TP/horizonte), descuento γ^duración en el replay/rollout buffer, dos algoritmos de SB3 (PPO y DQN) con early stopping por validación y costo de entrenamiento como hiperparámetro contra la sobreoperación, protocolo walk-forward de 4 folds con 3 semillas, benchmarks con costos, ablación por familia de variables y experimentos de sensibilidad (resolución intrabarra y retraso de una barra).

## Estructura

```
main.py                  punto de entrada único
code/data.py             carga, features causales, folds y normalizador por fold, análisis de variables
code/env.py              entorno Gymnasium semi-Markov (decide al cierre de t, llena en la apertura de t+1)
code/reward.py           función de contribución terminal (retorno neto de costos al cierre)
code/train.py            SB3 por fold y semilla, buffers semi-Markov, calibración de SL/TP
code/evaluate.py         curva valuada a mercado, métricas, benchmarks, peores operaciones
code/plots.py            EDA, curvas de entrenamiento, curvas de capital, drawdown
scripts/download_sp500.py  descarga del benchmark S&P 500
data/                    BTCUSDT horario (Canvas) y S&P 500 diario
artifacts/               artefactos que genera main.py
tests/                   pruebas con pytest
docs/                    reporte, walkthrough y presentación en PDF
```

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --index-url https://pypi.org/simple -r requirements.txt
python scripts/download_sp500.py   # solo si data/sp500_daily.csv no existe
```

## Reproducción

```bash
python main.py
```

Corre todo el pipeline con semillas fijas (42 global; 0, 1 y 2 para los agentes) y escribe los artefactos en `artifacts/`. En una laptop con CPU tarda entre 30 y 60 minutos. Para entrenar en paralelo: `python main.py --folds 1 3` y `python main.py --folds 2 4` en dos terminales y luego `python main.py`. Para una prueba rápida (1 fold, 1 semilla, pocos pasos): `python main.py --quick`.

Los modelos entrenados se guardan en `artifacts/models/` (fuera de git); si existen, `main.py` los reutiliza en lugar de reentrenar.

## Pruebas

```bash
pytest tests/
```

1. `check_env` de Gymnasium y SB3 sin advertencias.
2. Causalidad: recalcular la observación con datos hasta *i* da el mismo vector que con la serie completa, y alterar el futuro no la cambia.
3. Operación de referencia calculada a mano (take-profit, horizonte y ambigüedad intrabarra).
4. Identidad contable: capital final = capital inicial + suma del P&L neto de la bitácora.

## Uso de asistencia de IA

Se usó Claude (Anthropic) como asistente de programación para: la primera versión del entorno y sus pruebas, la refactorización del código a módulos, los buffers semi-Markov de SB3 (`train.py`), las funciones de métricas y gráficas, y la revisión de redacción del reporte. Las decisiones de diseño (estado, espacio de acciones, contribución, episodio, calibración de SL/TP) y la interpretación de resultados son del equipo, y ambas integrantes revisamos y podemos explicar el código entregado.

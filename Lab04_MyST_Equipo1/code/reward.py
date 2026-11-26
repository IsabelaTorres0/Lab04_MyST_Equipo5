"""Funciones de contribución del Lab 04.

Diseño semi-Markov: la contribución es TERMINAL (se paga al cierre de la posición).
Mientras el agente está plano la contribución por paso es 0.
Los costos (0.125% por lado) forman parte del P&L neto que se premia.
"""
import numpy as np


def trade_outcome(side: int, entry: float, exit_: float, cost: float):
    """Devuelve (gross, costs, net) como fracción del nocional (posición 1x, sin apalancamiento).

    side=+1 largo, -1 corto. Costo por lado `cost` sobre el nocional de cada lado:
    entrada = cost * 1, salida = cost * exit/entry.
    """
    gross = side * (exit_ / entry - 1.0)
    costs = cost * (1.0 + exit_ / entry)
    return gross, costs, gross - costs


def trade_reward(net_return: float, duration: int = 1, mode: str = "net_return") -> float:
    """Contribución terminal de una operación cerrada."""
    if mode == "net_return":
        return float(net_return)
    if mode == "log_net_return":
        return float(np.log1p(max(net_return, -0.999999)))
    raise ValueError(f"modo de recompensa desconocido: {mode}")

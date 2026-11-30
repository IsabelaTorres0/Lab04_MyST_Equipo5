"""Métricas de desempeño, benchmarks con costos y análisis de la bitácora de operaciones."""
from __future__ import annotations

import numpy as np
import pandas as pd

BARS_PER_YEAR = 24 * 365
COST = 0.00125


def mark_to_market(trades: pd.DataFrame, df: pd.DataFrame, init_cash: float = 100_000.0) -> pd.Series:
    """Curva de capital horaria valuada a mercado a partir de la bitácora.

    Entre operaciones el capital es constante; dentro de una operación se valúa al cierre de cada barra
    descontando el costo de entrada; en la barra de salida se usa el P&L neto registrado.
    """
    eq = pd.Series(np.nan, index=df.index)
    eq.iloc[0] = init_cash
    close = df["close"]
    for tr in trades.itertuples():
        seg = close.loc[tr.entry_time:tr.exit_time]
        path = tr.size * (1 - COST + tr.side * (seg / tr.entry_price - 1.0))
        path.iloc[-1] = tr.size + tr.net_pnl
        eq.loc[seg.index] = path.values
        prev = eq.index.get_loc(tr.entry_time) - 1
        if prev >= 0 and np.isnan(eq.iloc[prev]):
            eq.iloc[prev] = tr.size
    return eq.ffill()


def buy_and_hold(df: pd.DataFrame, init_cash: float = 100_000.0) -> pd.Series:
    """Comprar en la apertura de la primera barra y vender al cierre de la última, con 0.125% por lado."""
    units = init_cash * (1 - COST) / df["open"].iloc[0]
    eq = units * df["close"]
    eq.iloc[-1] *= (1 - COST)
    return eq


def sp500_benchmark(sp: pd.Series | None, index: pd.DatetimeIndex, init_cash: float = 100_000.0) -> pd.Series | None:
    """Indexar al S&P 500 (cierre diario, llevado a horario con el último dato conocido), con costos."""
    if sp is None:
        return None
    s = sp.reindex(sp.index.union(index)).ffill().reindex(index).bfill()
    eq = init_cash * (1 - COST) * s / s.iloc[0]
    eq.iloc[-1] *= (1 - COST)
    return eq


def metrics(equity: pd.Series, trades: pd.DataFrame | None = None) -> dict:
    """Métricas exigidas por el laboratorio sobre una curva de capital horaria."""
    r = equity.pct_change().dropna()
    years = len(r) / BARS_PER_YEAR
    total = equity.iloc[-1] / equity.iloc[0] - 1
    ann = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else np.nan
    vol = r.std() * np.sqrt(BARS_PER_YEAR)
    sharpe = r.mean() / r.std() * np.sqrt(BARS_PER_YEAR) if r.std() > 0 else 0.0
    downside = r[r < 0].std()
    sortino = r.mean() / downside * np.sqrt(BARS_PER_YEAR) if downside and downside > 0 else 0.0
    dd = equity / equity.cummax() - 1
    mdd = dd.min()
    out = dict(total_return=total, annual_return=ann, annual_vol=vol, sharpe=sharpe, sortino=sortino,
               max_drawdown=mdd, calmar=ann / abs(mdd) if mdd < 0 else np.nan)
    if trades is not None:
        n = len(trades)
        out.update(
            n_trades=n,
            hit_rate=(trades["net_pnl"] > 0).mean() if n else np.nan,
            avg_duration_h=trades["duration"].mean() if n else np.nan,
            turnover_annual=(2 * trades["size"].sum() / equity.mean()) / years if n and years > 0 else 0.0,
        )
    return out


def add_alpha(m: dict, bench: dict[str, dict]) -> dict:
    """Retorno en exceso (total y anualizado) contra cada benchmark."""
    for name, b in bench.items():
        m[f"alpha_total_vs_{name}"] = m["total_return"] - b["total_return"]
        m[f"alpha_annual_vs_{name}"] = m["annual_return"] - b["annual_return"]
    return m


def aggregate(per_fold: pd.DataFrame, group: str = "strategy") -> pd.DataFrame:
    """Media y desviación estándar entre folds."""
    num = per_fold.select_dtypes("number").columns.drop("fold", errors="ignore")
    agg = per_fold.groupby(group)[num].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def worst_trades(trades: pd.DataFrame, raw: pd.DataFrame, state_cols: list[str], k: int = 3) -> pd.DataFrame:
    """Las k operaciones con mayor pérdida neta en % del capital, con las variables de estado en el momento de decidir (t)."""
    w = trades.assign(net_return=trades["net_pnl"] / trades["size"]).nsmallest(k, "net_return").copy()
    decision_t = w["entry_time"] - pd.Timedelta(hours=1)
    states = raw.reindex(decision_t)[state_cols].reset_index(drop=True)
    return pd.concat([w.reset_index(drop=True), states.add_prefix("state_")], axis=1)


def max_drawdown_window(equity: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """(pico, valle, recuperación o fin) del mayor drawdown."""
    dd = equity / equity.cummax() - 1
    trough = dd.idxmin()
    peak = equity.loc[:trough].idxmax()
    after = equity.loc[trough:]
    rec = after[after >= equity.loc[peak]]
    end = rec.index[0] if len(rec) else equity.index[-1]
    return peak, trough, end

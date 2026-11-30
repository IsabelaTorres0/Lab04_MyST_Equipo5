"""Figuras y reportes gráficos: EDA, curvas de entrenamiento, curvas de capital y drawdown."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from statsmodels.tsa.stattools import acf, adfuller, kpss

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})

REGIMES = [
    ("Burbuja 2017", "2017-09-16", "2017-12-17"),
    ("Bajista 2018", "2017-12-18", "2018-12-15"),
    ("Recuperación y COVID", "2018-12-16", "2020-03-31"),
    ("Alcista 2020-21", "2020-04-01", "2021-11-10"),
    ("Bajista 2022 (Luna/FTX)", "2021-11-11", "2022-11-21"),
    ("Recuperación y ETF 2023-24", "2022-11-22", "2024-12-31"),
]


def regime_table(df: pd.DataFrame) -> pd.DataFrame:
    """Volatilidad, tendencia y drawdown por régimen (solo datos de entrenamiento)."""
    rows = []
    for name, a, b in REGIMES:
        seg = df.loc[a:b]
        if len(seg) < 100:
            continue
        r = np.log(seg["close"]).diff().dropna()
        dd = seg["close"] / seg["close"].cummax() - 1
        rows.append(dict(regimen=name, inicio=a, fin=b, barras=len(seg),
                         retorno_total=seg["close"].iloc[-1] / seg["close"].iloc[0] - 1,
                         vol_anual=r.std() * np.sqrt(8760), max_drawdown=dd.min(),
                         curtosis=r.kurt()))
    return pd.DataFrame(rows)


def stationarity_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """ADF y KPSS sobre una submuestra (cada 6 barras) para que sea rápido."""
    rows = []
    for c in cols:
        x = df[c].dropna().iloc[::6]
        adf_p = adfuller(x, maxlag=24, autolag=None)[1]
        try:
            kpss_p = kpss(x, nlags=24)[1]
        except Exception:
            kpss_p = np.nan
        rows.append(dict(variable=c, adf_pvalue=adf_p, kpss_pvalue=kpss_p))
    return pd.DataFrame(rows)


def eda_pdf(train: pd.DataFrame, out: Path) -> dict[str, pd.DataFrame]:
    """btcusdt_eda.pdf con regímenes, distribución de retornos, ACF y estacionariedad."""
    r = np.log(train["close"]).diff().dropna()
    reg = regime_table(train)
    tmp = train.assign(log_close=np.log(train["close"]), abs_ret=r.abs())
    stat = stationarity_table(tmp, ["log_close", "ret_1", "ret_24", "vol_168", "dist_sma_168", "volume_z", "abs_ret"])
    with PdfPages(out) as pdf:
        fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        ax[0].semilogy(train.index, train["close"], lw=0.7)
        colors = plt.cm.Set2(np.linspace(0, 1, len(REGIMES)))
        for (name, a, b), col in zip(REGIMES, colors):
            ax[0].axvspan(pd.Timestamp(a), pd.Timestamp(b), color=col, alpha=0.25, label=name)
        ax[0].set_title("BTCUSDT (escala log) y regímenes en el entrenamiento del fold 4")
        ax[0].set_ylabel("precio USDT")
        ax[0].legend(fontsize=7, ncol=3)
        vol30 = r.rolling(720).std() * np.sqrt(8760)
        ax[1].plot(vol30.index, vol30, lw=0.7, color="tab:red")
        ax[1].set_title("Volatilidad anualizada móvil de 30 días")
        ax[1].set_ylabel("vol anual")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 3 + 0.3 * len(reg)))
        ax.axis("off")
        show = reg.copy()
        for c in ["retorno_total", "vol_anual", "max_drawdown"]:
            show[c] = (show[c] * 100).map("{:.1f}%".format)
        show["curtosis"] = show["curtosis"].map("{:.1f}".format)
        ax.table(cellText=show.values, colLabels=show.columns, loc="center").scale(1, 1.6)
        ax.set_title("Caracterización de regímenes (datos de entrenamiento)")
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].hist(r.clip(-0.05, 0.05), bins=200, density=True, alpha=0.7, label="retorno log horario")
        x = np.linspace(-0.05, 0.05, 400)
        ax[0].plot(x, np.exp(-0.5 * (x / r.std()) ** 2) / (r.std() * np.sqrt(2 * np.pi)), "k--", label="normal")
        ax[0].set_title(f"Distribución de retornos (curtosis {r.kurt():.1f})")
        ax[0].set_xlabel("retorno"); ax[0].legend()
        lags = 168
        ax[1].plot(range(1, lags + 1), acf(r, nlags=lags)[1:], label="retornos")
        ax[1].plot(range(1, lags + 1), acf(r.abs(), nlags=lags)[1:], label="|retornos|")
        ax[1].axhline(1.96 / np.sqrt(len(r)), color="gray", ls=":")
        ax[1].axhline(-1.96 / np.sqrt(len(r)), color="gray", ls=":")
        ax[1].set_title("Autocorrelación (hasta 1 semana)"); ax[1].set_xlabel("rezago (horas)"); ax[1].legend()
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 4))
        ax.axis("off")
        s = stat.copy()
        s[["adf_pvalue", "kpss_pvalue"]] = s[["adf_pvalue", "kpss_pvalue"]].map("{:.3f}".format)
        ax.table(cellText=s.values, colLabels=s.columns, loc="center").scale(1, 1.6)
        ax.set_title("Pruebas de estacionariedad (ADF: H0 raíz unitaria; KPSS: H0 estacionaria)")
        pdf.savefig(fig); plt.close(fig)
    return {"regimes": reg, "stationarity": stat}


def training_curve(curves: dict[str, pd.DataFrame], out: Path, title: str):
    """Recompensa por episodio contra pasos, una línea por semilla, con media móvil y anotaciones."""
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, c in curves.items():
        if c.empty:
            continue
        sm = c["episode_reward"].rolling(20, min_periods=1).mean()
        ax.plot(c["timesteps"], sm, label=name)
    ax.axhline(0, color="k", lw=0.8)
    first = next(iter(curves.values()))
    if len(first) > 10:
        x_explore = first["timesteps"].iloc[len(first) // 5]
        ax.axvline(x_explore, color="gray", ls="--", lw=0.8)
        ax.annotate("fin de la fase más exploratoria", (x_explore, ax.get_ylim()[1]), fontsize=8,
                    ha="left", va="top")
    ax.set_xlabel("pasos de entrenamiento (decisiones)")
    ax.set_ylabel("recompensa por episodio (x100, media móvil 20)")
    ax.set_title(title); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def equity_curves(curves: dict[str, pd.Series], out: Path, title: str, band: tuple | None = None):
    """Estrategia contra benchmarks en el periodo de prueba."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name, s in curves.items():
        if s is not None:
            ax.plot(s.index, s / s.iloc[0], label=name, lw=1.1)
    if band is not None:
        lo, hi = band
        ax.fill_between(lo.index, lo / lo.iloc[0], hi / hi.iloc[0], alpha=0.2, label="rango entre semillas")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_ylabel("capital (base 1)"); ax.set_title(title); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def drawdown_episode(df: pd.DataFrame, trades: pd.DataFrame, equity: pd.Series, window, out: Path, title: str):
    """Precio y acciones del agente en el periodo de mayor drawdown."""
    peak, trough, end = window
    a, b = peak - pd.Timedelta(days=3), end + pd.Timedelta(days=3)
    px = df["close"].loc[a:b]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(px.index, px, color="k", lw=0.8)
    t = trades[(trades["entry_time"] >= a) & (trades["entry_time"] <= b)]
    for side, mk, col, lab in [(1, "^", "tab:green", "entrada larga"), (-1, "v", "tab:red", "entrada corta")]:
        s = t[t["side"] == side]
        ax[0].scatter(s["entry_time"], s["entry_price"], marker=mk, color=col, s=30, label=lab, zorder=3)
    ax[0].scatter(t["exit_time"], t["exit_price"], marker="x", color="gray", s=18, label="salida", zorder=3)
    ax[0].axvspan(peak, trough, color="tab:red", alpha=0.08)
    ax[0].set_ylabel("precio"); ax[0].legend(fontsize=8); ax[0].set_title(title)
    eq = equity.loc[a:b]
    ax[1].plot(eq.index, eq / equity.loc[peak] - 1, color="tab:blue")
    ax[1].set_ylabel("capital vs pico"); ax[1].axhline(0, color="k", lw=0.6)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def bar_chart(df: pd.DataFrame, x: str, y: str, out: Path, title: str, ylabel: str, yerr: str | None = None):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(df[x], df[y], yerr=df[yerr] if yerr else None, capsize=4, color="tab:blue", alpha=0.8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel(ylabel); ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)

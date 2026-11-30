"""Carga de BTCUSDT horario, features causales, folds walk-forward y normalización por fold.

Regla de causalidad: toda columna en la fila t usa solo precios/volúmenes hasta el cierre de t.
El entorno decide al cierre de t y llena en la apertura de t+1, así que no hay look-ahead.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Binance_BTCUSDT_1h.csv"
SP500_PATH = ROOT / "data" / "sp500_daily.csv"

# Familias de variables (se usan en la ablación). La familia "creencia" es el estado de creencia de Powell:
# una estimación de la volatilidad con su incertidumbre, no un dato observado.
FEATURE_FAMILIES = {
    "momentum": ["ret_1", "ret_6", "ret_24", "ret_168", "rsi_14"],
    "volatilidad": ["vol_24", "vol_168", "range_1", "vol_ratio"],
    "tendencia": ["dist_sma_168", "dist_sma_720"],
    "volumen": ["volume_z"],
    "creencia": ["vol_ewm", "vol_ewm_se"],
}
FEATURES = [f for fam in FEATURE_FAMILIES.values() for f in fam]

FOLDS = {
    1: dict(train=("2017-08-01", "2021-12-31"), val=("2022-01-01", "2022-12-31"), test=("2023-01-01", "2023-12-31")),
    2: dict(train=("2017-08-01", "2022-12-31"), val=("2023-01-01", "2023-12-31"), test=("2024-01-01", "2024-12-31")),
    3: dict(train=("2017-08-01", "2023-12-31"), val=("2024-01-01", "2024-12-31"), test=("2025-01-01", "2025-12-31")),
    4: dict(train=("2017-08-01", "2024-12-31"), val=("2025-01-01", "2025-12-31"), test=("2026-01-01", "2026-04-30")),
}

WARMUP = 720  # barras que se descartan al inicio porque las ventanas largas aún no están completas


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Lee el CSV de CryptoDataDownload, ordena en el tiempo y deja OHLCV con índice horario."""
    df = pd.read_csv(path, skiprows=1)
    unix = df["Unix"].astype("int64")
    unix = np.where(unix > 1e14, unix // 1000, unix)  # algunas filas vienen en microsegundos
    df["date"] = pd.to_datetime(unix, unit="ms").floor("h")
    df = df.sort_values("date").drop_duplicates("date").set_index("date")
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                            "Volume USDT": "volume"})
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down.replace(0, np.nan))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula features causales. Solo usa rolling/ewm hacia atrás, nunca shift negativo."""
    out = df.copy()
    lc = np.log(out["close"])
    r1 = lc.diff()
    out["ret_1"] = r1
    out["ret_6"] = lc.diff(6)
    out["ret_24"] = lc.diff(24)
    out["ret_168"] = lc.diff(168)
    out["rsi_14"] = (_rsi(out["close"]) - 50) / 50
    out["vol_24"] = r1.rolling(24).std()
    out["vol_168"] = r1.rolling(168).std()
    out["range_1"] = np.log(out["high"] / out["low"])
    out["vol_ratio"] = np.log(out["vol_24"] / out["vol_168"])
    out["dist_sma_168"] = out["close"] / out["close"].rolling(168).mean() - 1
    out["dist_sma_720"] = out["close"] / out["close"].rolling(720).mean() - 1
    lv = np.log1p(out["volume"])
    out["volume_z"] = (lv - lv.rolling(168).mean()) / lv.rolling(168).std()
    # Creencia: varianza EWMA (RiskMetrics, lambda=0.97) y su error estándar aproximado
    lam = 0.97
    var = (r1 ** 2).ewm(alpha=1 - lam, adjust=False).mean()
    out["vol_ewm"] = np.sqrt(var)
    n_eff = (1 + lam) / (1 - lam)
    out["vol_ewm_se"] = out["vol_ewm"] / np.sqrt(2 * n_eff)
    # Volatilidad a horizonte usada por el gestor de posiciones para SL/TP (causal)
    out["sigma_h"] = out["vol_168"]
    return out.replace([np.inf, -np.inf], np.nan)


def load_dataset() -> pd.DataFrame:
    """Datos completos con features y sin el periodo de calentamiento."""
    feats = build_features(load_raw())
    feats = feats.iloc[WARMUP:]
    return feats.dropna(subset=FEATURES + ["sigma_h"])


@dataclass
class Normalizer:
    """Estandarización robusta (mediana / IQR) ajustada SOLO con el train de cada fold."""
    center: pd.Series
    scale: pd.Series

    @classmethod
    def fit(cls, train: pd.DataFrame, cols: list[str]) -> "Normalizer":
        q75, q25 = train[cols].quantile(0.75), train[cols].quantile(0.25)
        scale = (q75 - q25).replace(0, 1.0)
        return cls(center=train[cols].median(), scale=scale)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        cols = list(self.center.index)
        out[cols] = ((df[cols] - self.center) / self.scale).clip(-8, 8)
        return out


def split_fold(data: pd.DataFrame, fold: int) -> dict[str, pd.DataFrame]:
    """Regresa train/val/test del fold con las features normalizadas con estadísticos del train."""
    spec = FOLDS[fold]
    parts = {k: data.loc[a:b] for k, (a, b) in spec.items()}
    norm = Normalizer.fit(parts["train"], FEATURES)
    return {k: norm.transform(v) for k, v in parts.items()} | {"normalizer": norm}


def load_sp500() -> pd.Series | None:
    """Serie diaria de cierre del S&P 500 si se agregó data/sp500_daily.csv (columnas Date, Close)."""
    if not SP500_PATH.exists():
        return None
    s = pd.read_csv(SP500_PATH, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    return s.astype(float)


def feature_analysis(train: pd.DataFrame, cols: list[str] = FEATURES, horizon: int = 24, seed: int = 42) -> pd.DataFrame:
    """Relación variable-objetivo SOLO en el train del fold.

    Objetivo: retorno log de las siguientes `horizon` horas (dirección) y su valor absoluto (magnitud).
    El objetivo mira al futuro, pero solo se usa para este análisis, nunca como entrada del agente.
    """
    from scipy.stats import spearmanr
    from sklearn.feature_selection import mutual_info_regression
    from statsmodels.tsa.stattools import adfuller

    lc = np.log(train["close"])
    fwd = (lc.shift(-horizon) - lc).rename("fwd")
    d = pd.concat([train[cols], fwd], axis=1).dropna()
    sub = d.iloc[::6]  # submuestra para MI y ADF
    mi_dir = mutual_info_regression(sub[cols], sub["fwd"], random_state=seed)
    mi_abs = mutual_info_regression(sub[cols], sub["fwd"].abs(), random_state=seed)
    rows = []
    for i, c in enumerate(cols):
        fam = next(f for f, v in FEATURE_FAMILIES.items() if c in v)
        rows.append(dict(
            variable=c, familia=fam,
            spearman_fwd24=spearmanr(d[c], d["fwd"]).statistic,
            spearman_abs_fwd24=spearmanr(d[c], d["fwd"].abs()).statistic,
            mi_fwd24=mi_dir[i], mi_abs_fwd24=mi_abs[i],
            acf_lag1=d[c].autocorr(1), acf_lag24=d[c].autocorr(24),
            adf_pvalue=adfuller(sub[c], maxlag=24, autolag=None)[1],
        ))
    return pd.DataFrame(rows)

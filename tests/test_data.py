"""Test 2 (causalidad) y propiedades del normalizador por fold."""
import numpy as np
import pandas as pd

from data import FEATURES, Normalizer, build_features, load_raw


def _raw_slice(n=3000):
    return load_raw().iloc[:n]


def test_causalidad_observacion():
    """Recalcular las features con datos hasta i da el mismo vector que con la serie completa."""
    raw = _raw_slice()
    full = build_features(raw)
    for i in (900, 1500, 2999):
        parcial = build_features(raw.iloc[: i + 1])
        a = full[FEATURES].iloc[i].to_numpy(float)
        b = parcial[FEATURES].iloc[-1].to_numpy(float)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)


def test_causalidad_ante_futuro_alterado():
    """Cambiar precios después de i no altera la observación en i."""
    raw = _raw_slice()
    i = 2000
    alterado = raw.copy()
    alterado.iloc[i + 1:, :4] *= 3.0
    a = build_features(raw)[FEATURES].iloc[i]
    b = build_features(alterado)[FEATURES].iloc[i]
    pd.testing.assert_series_equal(a, b)


def test_normalizador_usa_solo_train():
    df = pd.DataFrame({"x": np.r_[np.zeros(50), np.ones(50) * 1000]})
    norm = Normalizer.fit(df.iloc[:50].assign(x=np.arange(50.0)), ["x"])
    out = norm.transform(df)
    assert norm.center["x"] == 24.5          # estadístico calculado con el train
    assert out["x"].iloc[-1] == 8.0          # recortado, no re-ajustado con datos nuevos

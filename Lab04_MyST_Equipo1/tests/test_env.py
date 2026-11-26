import warnings

import numpy as np
import pandas as pd
import pytest
from env import TradingEnv

COST = 0.00125


def make_df(bars):
    idx = pd.date_range("2024-01-01", periods=len(bars), freq="h")
    df = pd.DataFrame(bars, columns=["open", "high", "low", "close"], index=idx)
    df["f1"] = 0.0
    return df


def test_check_env_sin_advertencias():
    """Test 1: check_env sin advertencias (Gymnasium siempre; SB3 si está instalado)."""
    from gymnasium.utils.env_checker import check_env as gym_check
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    df = pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c, "f1": rng.normal(size=300)})
    env = TradingEnv(df, ["f1"], episode_len=100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gym_check(env, skip_render_check=True)
        try:
            from stable_baselines3.common.env_checker import check_env as sb3_check
        except (ImportError, OSError):
            pytest.skip("SB3/torch no disponible: parte SB3 de check_env no ejecutada")
        sb3_check(env, warn=True)


def test_operacion_de_referencia_take_profit():
    """Test 3: trayectoria a mano. Largo entra en open[1]=100; TP=103 se toca en la barra 2."""
    df = make_df([(100, 100, 100, 100),
                  (100, 101, 99.5, 100.5),
                  (100.5, 103.5, 100, 102),
                  (102, 102, 101, 101.5),
                  (101.5, 102, 101, 101.8),
                  (101.8, 102, 101, 101.9)])
    env = TradingEnv(df, ["f1"], horizon=3, sl_pct=0.02, tp_pct=0.03, episode_len=None)
    env.reset(options={"start": 0})
    _, r, term, trunc, info = env.step(1)
    net = 0.03 - (COST + COST * 1.03)           # 0.0274625
    assert info["exit_reason"] == "take_profit"
    assert info["duration"] == 2
    assert r == pytest.approx(net)
    assert info["equity"] == pytest.approx(102_746.25)
    assert env.t == 2 and not term and not trunc


def test_stop_primero_ante_ambiguedad():
    df = make_df([(100, 100, 100, 100), (100, 104, 97, 100), (100, 100, 100, 100)])
    e1 = TradingEnv(df, ["f1"], episode_len=None, stop_first=True)
    e1.reset(options={"start": 0})
    _, r1, *_, i1 = e1.step(1)
    e2 = TradingEnv(df, ["f1"], episode_len=None, stop_first=False)
    e2.reset(options={"start": 0})
    _, r2, *_, i2 = e2.step(1)
    assert i1["exit_reason"] == "stop" and i1["ambiguous"]
    assert i2["exit_reason"] == "take_profit" and r2 > r1


def test_cierre_por_horizonte():
    df = make_df([(100, 100, 100, 100), (100, 100.5, 99.5, 100.2), (100.2, 100.5, 99.8, 100.1),
                  (100.1, 100.6, 99.9, 100.4), (100.4, 100.5, 100.0, 100.3)])
    env = TradingEnv(df, ["f1"], horizon=3, episode_len=None)
    env.reset(options={"start": 0})
    _, r, *_, info = env.step(1)
    assert info["exit_reason"] == "horizonte" and info["duration"] == 3
    assert r == pytest.approx(0.004 - (COST + COST * 1.004))


def test_identidad_contable():
    """Test 4: capital final = capital inicial + suma del P&L neto de la bitácora."""
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2000)))
    df = pd.DataFrame({"open": c, "high": c * 1.004, "low": c * 0.996, "close": c, "f1": 0.0})
    env = TradingEnv(df, ["f1"], episode_len=1500)
    env.reset(seed=0, options={"start": 0})
    env.action_space.seed(0)
    done = False
    while not done:
        _, _, term, trunc, info = env.step(env.action_space.sample())
        done = term or trunc
    log = env.trade_log()
    assert len(log) > 10
    assert info["equity"] == pytest.approx(env.init_cash + log["net_pnl"].sum())

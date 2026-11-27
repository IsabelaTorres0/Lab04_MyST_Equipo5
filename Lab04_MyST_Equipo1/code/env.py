"""Entorno Gymnasium semi-Markov para BTCUSDT horario.

Convenciones (fijadas para evitar look-ahead):
  * El agente decide al CIERRE de la barra t usando solo información hasta t.
  * La orden se llena en la APERTURA de t+1 (entry_idx = t+1), sin slippage.
  * Acciones: 0 = plano (avanza una barra), 1 = largo, 2 = corto.
    Las decisiones ocurren solo estando planos, por eso no existen acciones inválidas
    ni acción de cierre explícita (el cierre lo gestiona el gestor de posiciones).
  * Una operación se cierra en el primero de: stop-loss, take-profit, horizonte.
    Si la ventana de datos se acaba antes: cierre forzado (razón "cierre").
  * Ambigüedad intrabarra (SL y TP tocados en la misma barra): `stop_first=True` por defecto.
  * Un step con posición abierta simula internamente todas las barras hasta el cierre
    (semi-Markov): info["duration"] trae la duración real para el replay buffer.
  * Posición unitaria 1x (todo el capital, sin apalancamiento).

Entorno Gymnasium semi-Markov para BTCUSDT horario (v2: SL/TP admite arrays causales).
"""
from __future__ import annotations
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

OBS_CLIP = 10.0
FLAT, LONG, SHORT = 0, 1, 2


def trade_outcome(side, entry, exit_, cost):
    gross = side * (exit_ / entry - 1.0)
    costs = cost * (1.0 + exit_ / entry)
    return gross, costs, gross - costs


def trade_reward(net_return, duration=1, mode="net_return"):
    if mode == "net_return":
        return float(net_return)
    if mode == "log_net_return":
        return float(np.log1p(max(net_return, -0.999999)))
    raise ValueError(f"modo de recompensa desconocido: {mode}")


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, df, feature_cols, horizon=24, sl_pct=0.02, tp_pct=0.03, cost=0.00125,
                 init_cash=100_000.0, episode_len=720, ruin_frac=0.5, stop_first=True,
                 reward_mode="net_return"):
        super().__init__()
        cols = ["open", "high", "low", "close", *feature_cols]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"faltan columnas: {missing}")
        if len(df) < 3:
            raise ValueError("el DataFrame necesita al menos 3 barras")
        self.index = df.index
        self.o, self.h, self.l, self.c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        self.X = df[list(feature_cols)].to_numpy(np.float32)
        if not np.isfinite(self.X).all():
            raise ValueError("las features contienen NaN/inf (descarta el calentamiento antes)")
        n = len(df)
        if episode_len is not None and episode_len > n - 1:
            raise ValueError("episode_len excede los datos disponibles")

        # SL/TP: escalar fijo o array causal alineado con df (p.ej. k * ATR% calculado solo con datos pasados)
        self.sl_arr = np.asarray(sl_pct, float) if not np.isscalar(sl_pct) else None
        self.sl_scalar = sl_pct if np.isscalar(sl_pct) else None
        self.tp_arr = np.asarray(tp_pct, float) if not np.isscalar(tp_pct) else None
        self.tp_scalar = tp_pct if np.isscalar(tp_pct) else None
        for arr, nombre in ((self.sl_arr, "sl_pct"), (self.tp_arr, "tp_pct")):
            if arr is not None and len(arr) != n:
                raise ValueError(f"{nombre} como array debe tener la misma longitud que df")

        self.horizon, self.cost = horizon, cost
        self.init_cash, self.episode_len, self.ruin_frac = init_cash, episode_len, ruin_frac
        self.stop_first, self.reward_mode = stop_first, reward_mode
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(-OBS_CLIP, OBS_CLIP, shape=(self.X.shape[1] + 2,), dtype=np.float32)
        self._trades = []

    def _obs(self):
        extra = [self.equity / self.init_cash - 1.0, self.equity / self.peak - 1.0]
        return np.clip(np.concatenate([self.X[self.t], extra]), -OBS_CLIP, OBS_CLIP).astype(np.float32)

    def trade_log(self):
        return pd.DataFrame(self._trades)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        n = len(self.c)
        start = (options or {}).get("start")
        if self.episode_len is None:
            start, self.end = (0 if start is None else start), n - 1
        else:
            if start is None:
                start = int(self.np_random.integers(0, n - 1 - self.episode_len + 1))
            self.end = start + self.episode_len
        self.t = start
        self.equity = self.peak = self.init_cash
        self._trades = []
        return self._obs(), {"start": start}

    def step(self, action):
        a = int(action)
        if a == FLAT:
            self.t += 1
            return self._obs(), 0.0, False, self.t >= self.end, {"duration": 1, "equity": self.equity}

        side = 1 if a == LONG else -1
        entry_idx = self.t + 1
        entry = self.o[entry_idx]
        sl_now = self.sl_scalar if self.sl_scalar is not None else self.sl_arr[entry_idx]
        tp_now = self.tp_scalar if self.tp_scalar is not None else self.tp_arr[entry_idx]
        stop = entry * (1 - side * sl_now)
        take = entry * (1 + side * tp_now)
        last = min(entry_idx + self.horizon - 1, self.end)

        for j in range(entry_idx, last + 1):
            hit_sl = self.l[j] <= stop if side == 1 else self.h[j] >= stop
            hit_tp = self.h[j] >= take if side == 1 else self.l[j] <= take
            ambiguous = bool(hit_sl and hit_tp)
            if hit_sl and (self.stop_first or not hit_tp):
                gap = self.o[j] < stop if side == 1 else self.o[j] > stop
                exit_price, reason = (self.o[j] if gap else stop), "stop"
                break
            if hit_tp:
                exit_price, reason = take, "take_profit"
                break
            if j == last:
                exit_price = self.c[j]
                reason = "horizonte" if j == entry_idx + self.horizon - 1 else "cierre"
        exit_idx = j

        gross, costs, net = trade_outcome(side, entry, exit_price, self.cost)
        size = self.equity
        self.equity += size * net
        self.peak = max(self.peak, self.equity)
        duration = exit_idx - entry_idx + 1
        self._trades.append(dict(
            entry_time=self.index[entry_idx], exit_time=self.index[exit_idx], side=side,
            exit_reason=reason, entry_price=entry, exit_price=exit_price, size=size,
            gross_pnl=size * gross, costs=size * costs, net_pnl=size * net,
            duration=duration, ambiguous=ambiguous, sl_pct=sl_now, tp_pct=tp_now))

        self.t = exit_idx
        reward = trade_reward(net, duration, self.reward_mode)
        terminated = bool(self.equity <= self.ruin_frac * self.init_cash)
        truncated = bool(self.t >= self.end and not terminated)
        info = {"duration": duration, "exit_reason": reason, "ambiguous": ambiguous,
                "net_return": net, "equity": self.equity}
        return self._obs(), reward, terminated, truncated, info

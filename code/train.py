"""Entrenamiento con Stable-Baselines3 por fold y semilla, con descuento semi-Markov gamma^duración.

En el entorno un step puede durar 1 barra (plano) o toda la vida de la operación. Por eso el
descuento entre s_t y s_{t+1} debe ser gamma**duración y no gamma fijo:
  * DQN: un ReplayBuffer que guarda info["duration"] y entrega `discounts` = gamma**d al target.
  * PPO: un RolloutBuffer cuyo GAE usa gamma**d por paso; la duración la escribe un callback.
"""
from __future__ import annotations

import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch as th
from gymnasium.wrappers import TransformReward
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.buffers import ReplayBuffer, RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.vec_env import DummyVecEnv

from env import TradingEnv

GAMMA = 0.99
REWARD_SCALE = 100.0      # la contribución es un retorno (~0.01); se escala para estabilizar gradientes
EPISODE_LEN = 720         # 30 días de barras horarias por episodio de entrenamiento
HORIZON = 24
K_SL, K_TP = 1.0, 1.5     # SL/TP = k * sigma_168h * sqrt(H), calibrados en artifacts/calibration_sltp.csv


def sltp_arrays(df: pd.DataFrame, horizon: int = HORIZON, k_sl: float = K_SL, k_tp: float = K_TP):
    """Niveles de SL/TP como fracción del precio, causales (sigma de las 168 barras previas)."""
    sigma_h = df["sigma_h"].to_numpy() * np.sqrt(horizon)
    return k_sl * sigma_h, k_tp * sigma_h


def make_env(df, features, episode_len=EPISODE_LEN, ruin_frac=0.5, stop_first=True, scale=True):
    """Entorno con SL/TP calibrados. Para evaluación se usa episode_len=None (periodo completo)."""
    sl, tp = sltp_arrays(df)
    env = TradingEnv(df, features, horizon=HORIZON, sl_pct=sl, tp_pct=tp, episode_len=episode_len,
                     ruin_frac=ruin_frac, stop_first=stop_first)
    if scale:
        env = TransformReward(env, lambda r: REWARD_SCALE * r)
    return env


# ----------------------------------------------------------------------------- DQN semi-Markov
class SemiMarkovReplayBuffer(ReplayBuffer):
    """Guarda (s_apertura, a, r_cierre, s_cierre, duración) y devuelve gamma**duración como descuento."""

    def __init__(self, *args, gamma: float = GAMMA, **kwargs):
        super().__init__(*args, **kwargs)
        self.gamma = gamma
        self.durations = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        self.durations[self.pos] = np.array([info.get("duration", 1) for info in infos], dtype=np.float32)
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        s = super()._get_samples(batch_inds, env)
        # super() muestrea env_indices al azar; con n_envs=1 siempre es 0
        disc = self.gamma ** self.durations[batch_inds, 0].reshape(-1, 1)
        return ReplayBufferSamples(s.observations, s.actions, s.next_observations, s.dones, s.rewards,
                                   discounts=self.to_torch(disc))


# ----------------------------------------------------------------------------- PPO semi-Markov
class SemiMarkovRolloutBuffer(RolloutBuffer):
    """GAE con descuento gamma**duración por transición."""

    def reset(self):
        super().reset()
        self.durations = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)

    def compute_returns_and_advantage(self, last_values, dones):
        last_values = last_values.clone().cpu().numpy().flatten()
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.values[step + 1]
            g = self.gamma ** self.durations[step]
            delta = self.rewards[step] + g * next_values * next_non_terminal - self.values[step]
            last_gae_lam = delta + g * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam
        self.returns = self.advantages + self.values


class DurationCallback(BaseCallback):
    """Escribe info['duration'] en el RolloutBuffer antes de que PPO agregue la transición."""

    def _on_step(self) -> bool:
        buf = self.model.rollout_buffer
        if isinstance(buf, SemiMarkovRolloutBuffer):
            buf.durations[buf.pos] = [info.get("duration", 1) for info in self.locals["infos"]]
        return True


# ----------------------------------------------------------------------------- entrenamiento
PPO_GRID = {
    "ppo_lr3e-4_ent0.01": dict(learning_rate=3e-4, ent_coef=0.01),
    "ppo_lr1e-4_ent0.01": dict(learning_rate=1e-4, ent_coef=0.01),
    "ppo_lr3e-4_ent0.0": dict(learning_rate=3e-4, ent_coef=0.0),
}
DQN_GRID = {
    "dqn_lr1e-4": dict(learning_rate=1e-4),
    "dqn_lr5e-4": dict(learning_rate=5e-4),
}


def train_model(train_df, features, config_name: str, seed: int, timesteps: int, log_path: Path | None = None):
    """Entrena un modelo SB3 para un fold/semilla y devuelve (modelo, curva de episodios)."""
    env = make_env(train_df, features)
    env = Monitor(env, filename=str(log_path) if log_path else None)
    venv = DummyVecEnv([lambda: env])
    venv.seed(seed)
    policy_kwargs = dict(net_arch=[64, 64])
    if config_name.startswith("ppo"):
        model = PPO("MlpPolicy", venv, gamma=GAMMA, n_steps=1024, batch_size=256, n_epochs=5,
                    rollout_buffer_class=SemiMarkovRolloutBuffer, seed=seed, verbose=0,
                    policy_kwargs=policy_kwargs, device="cpu", **PPO_GRID[config_name])
        callback = DurationCallback()
    else:
        model = DQN("MlpPolicy", venv, gamma=GAMMA, buffer_size=50_000, learning_starts=2_000,
                    batch_size=128, train_freq=4, target_update_interval=1_000, exploration_fraction=0.3,
                    exploration_final_eps=0.05, replay_buffer_class=SemiMarkovReplayBuffer,
                    replay_buffer_kwargs=dict(gamma=GAMMA), seed=seed, verbose=0,
                    policy_kwargs=policy_kwargs, device="cpu", **DQN_GRID[config_name])
        callback = None
    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=callback)
    curve = pd.DataFrame({"episode_reward": env.get_episode_rewards(),
                          "episode_steps": env.get_episode_lengths()})
    curve["timesteps"] = curve["episode_steps"].cumsum()
    curve.attrs["seconds"] = time.time() - t0
    return model, curve


def run_policy(model_or_fn, df, features, stop_first=True, seed=0):
    """Corre una política sobre todo el periodo (sin truncar, sin ruina). Devuelve (trade_log, equity final)."""
    env = make_env(df, features, episode_len=None, ruin_frac=0.0, stop_first=stop_first, scale=False)
    obs, _ = env.reset(seed=seed, options={"start": 0})
    env.action_space.seed(seed)
    done = False
    while not done:
        if callable(model_or_fn):
            a = model_or_fn(env, obs)
        else:
            a, _ = model_or_fn.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(int(a))
        done = term or trunc
    return env.trade_log(), env.equity


def library_versions() -> dict:
    import gymnasium
    import stable_baselines3
    return {"stable_baselines3": stable_baselines3.__version__, "gymnasium": gymnasium.__version__,
            "torch": th.__version__, "numpy": np.__version__, "pandas": pd.__version__}


def calibrate_sltp(train_df: pd.DataFrame, horizons=(12, 24, 48), ks=((1.0, 1.5), (1.0, 2.0), (1.5, 2.0), (2.0, 3.0))):
    """Calibración de horizonte y SL/TP con entradas sistemáticas largas y cortas SOLO en train.

    Busca que las tres razones de salida estén representadas (no casi todo por horizonte) y que la
    ambigüedad intrabarra sea baja. Incluye la alternativa de SL/TP fijo en % (2%/3%) para comparar.
    """
    rows = []
    sig = train_df["sigma_h"].to_numpy()
    cands = [(h, ksl, ktp, "k*sigma") for h in horizons for ksl, ktp in ks] + [(24, 0.02, 0.03, "fijo %")]
    for h, a, b, kind in cands:
        sl = a * sig * np.sqrt(h) if kind == "k*sigma" else a
        tp = b * sig * np.sqrt(h) if kind == "k*sigma" else b
        for act, side in ((1, "largo"), (2, "corto")):
            env = TradingEnv(train_df, ["ret_1"], horizon=h, sl_pct=sl, tp_pct=tp, episode_len=None, ruin_frac=0.0)
            env.reset(options={"start": 0})
            done = False
            while not done:
                *_, term, trunc, _ = env.step(act)
                done = term or trunc
            lg = env.trade_log()
            year = pd.to_datetime(lg["entry_time"]).dt.year
            stop_by_year = lg.assign(y=year).groupby("y")["exit_reason"].apply(lambda s: (s == "stop").mean())
            rows.append(dict(tipo=kind, horizon=h, sl=a, tp=b, lado=side, n_trades=len(lg),
                             p_stop=(lg.exit_reason == "stop").mean(), p_tp=(lg.exit_reason == "take_profit").mean(),
                             p_horizonte=(lg.exit_reason == "horizonte").mean(), p_ambigua=lg["ambiguous"].mean(),
                             ret_bruto_medio=(lg.gross_pnl / lg["size"]).mean(), duracion_media=lg.duration.mean(),
                             p_stop_rango_entre_anios=stop_by_year.max() - stop_by_year.min()))
    return pd.DataFrame(rows)

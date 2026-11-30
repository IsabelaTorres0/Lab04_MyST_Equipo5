"""Punto de entrada único del pipeline del Lab 04.

    python main.py            # pipeline completo (todos los artefactos)
    python main.py --quick    # corrida corta para revisar que todo funciona

Etapas: datos y EDA -> calibración SL/TP -> análisis de variables -> líneas base -> búsqueda de
hiperparámetros en validación -> entrenamiento final por fold y semilla -> prueba (una sola vez) ->
experimentos de sensibilidad (intrabarra, retraso de una barra) -> ablación -> resumen.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))

from data import FEATURE_FAMILIES, FEATURES, FOLDS, feature_analysis, load_dataset, load_sp500, split_fold  # noqa: E402
from env import FLAT, LONG  # noqa: E402
from evaluate import (add_alpha, aggregate, buy_and_hold, mark_to_market, max_drawdown_window,  # noqa: E402
                      metrics, sp500_benchmark, worst_trades)
from plots import bar_chart, drawdown_episode, eda_pdf, equity_curves, training_curve  # noqa: E402
from train import DQN_GRID, PPO_GRID, calibrate_sltp, library_versions, run_policy, train_model  # noqa: E402

ART = ROOT / "artifacts"
SEED = 42
SEEDS = [0, 1, 2]


def set_seeds(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)


def strategy_metrics(trades, df, bench_eq: dict) -> dict:
    eq = mark_to_market(trades, df)
    m = metrics(eq, trades)
    return add_alpha(m, {k: metrics(v) for k, v in bench_eq.items() if v is not None})


def baselines(df, features, n_random: int = 10) -> pd.DataFrame:
    """Aleatorio (promedio de semillas), siempre largo y siempre plano, todos con costos."""
    rows = []
    for name, fn in [("siempre_plano", lambda env, obs: FLAT), ("siempre_largo", lambda env, obs: LONG)]:
        lg, eq = run_policy(fn, df, features)
        rows.append(dict(politica=name, semilla=0, retorno_total=eq / 1e5 - 1, n_trades=len(lg)))
    for s in range(n_random):
        lg, eq = run_policy(lambda env, obs: env.action_space.sample(), df, features, seed=s)
        rows.append(dict(politica="aleatorio", semilla=s, retorno_total=eq / 1e5 - 1, n_trades=len(lg)))
    return pd.DataFrame(rows)


def fit_cached(train_df, features, cfg, seed, timesteps, tag, val_df):
    """Entrena con early stopping en validación o, si ya existe en artifacts/models, carga modelo, curva e historial."""
    from stable_baselines3 import DQN, PPO
    stem = f"{tag}_{cfg}_seed{seed}_t{timesteps}_es".replace(".", "p")
    base = ART / "models" / stem
    zip_path, curve_path, hist_path = (base.with_name(stem + ext) for ext in (".zip", "_curve.csv", "_val.csv"))
    if zip_path.exists() and curve_path.exists() and hist_path.exists():
        algo = PPO if cfg.startswith("ppo") else DQN
        curve = pd.read_csv(curve_path)
        curve.attrs["seconds"] = float("nan")
        return algo.load(zip_path, device="cpu"), curve, pd.read_csv(hist_path)
    model, curve, hist = train_model(train_df, features, cfg, seed=seed, timesteps=timesteps, val_df=val_df)
    model.save(zip_path)
    curve.to_csv(curve_path, index=False)
    hist.to_csv(hist_path, index=False)
    return model, curve, hist


def lagged(df: pd.DataFrame, cols: list[str], lag: int = 1) -> pd.DataFrame:
    """Simula una fuente de datos retrasada: en t el agente ve las features de t-lag."""
    out = df.copy()
    out[cols] = out[cols].shift(lag).bfill()
    return out


def main(quick: bool = False, only_folds: list[int] | None = None):
    t_start = time.time()
    set_seeds()
    ART.mkdir(exist_ok=True)
    (ART / "models").mkdir(exist_ok=True)
    timesteps = 8_000 if quick else 50_000
    seeds = SEEDS[:1] if quick else SEEDS
    folds = [1] if quick else (only_folds or list(FOLDS))

    data = load_dataset()
    sp = load_sp500()
    print(f"datos: {data.shape}, {data.index[0]} a {data.index[-1]} | S&P 500: {'sí' if sp is not None else 'NO (falta data/sp500_daily.csv)'}")

    # 1. EDA sobre el entrenamiento más largo (fold 4): nunca toca validación ni prueba
    eda = eda_pdf(data.loc[:FOLDS[4]["train"][1]], ART / "btcusdt_eda.pdf")
    eda["regimes"].to_csv(ART / "regimes.csv", index=False)
    eda["stationarity"].to_csv(ART / "stationarity.csv", index=False)

    # 2. Calibración de horizonte y SL/TP con el train del fold 1
    calibrate_sltp(data.loc[:FOLDS[1]["train"][1]]).to_csv(ART / "calibration_sltp.csv", index=False)

    val_rows, test_rows, sens_rows, abl_rows, base_rows, seed_rows = [], [], [], [], [], []
    all_test_trades, corr_rows, es_rows = [], [], []
    for k in folds:
        print(f"\n===== fold {k} =====")
        parts = split_fold(data, k)
        tr, va, te = parts["train"], parts["val"], parts["test"]
        feature_analysis(tr).to_csv(ART / f"feature_analysis_fold_{k}.csv", index=False)

        b = baselines(te, FEATURES)
        b["fold"] = k
        base_rows.append(b)

        # 3. Búsqueda de hiperparámetros: semilla 0, criterio = Sharpe en validación
        bench_va = {"btc_bh": buy_and_hold(va), "sp500": sp500_benchmark(sp, va.index)}
        models, curves = {}, {}
        for cfg in list(PPO_GRID) + list(DQN_GRID):
            model, curve, hist = fit_cached(tr, FEATURES, cfg, 0, timesteps, f"fold{k}", va)
            lg, _ = run_policy(model, va, FEATURES)
            m = strategy_metrics(lg, va, bench_va)
            best = hist.loc[hist["val_sharpe"].idxmax()]
            val_rows.append(dict(fold=k, config=cfg, algoritmo=cfg.split("_")[0], semilla=0,
                                 cost_mult_train=float(cfg.split("_c")[-1]), best_step=int(best["step"]),
                                 sharpe_ultimo_checkpoint=hist["val_sharpe"].iloc[-1],
                                 train_seconds=round(curve.attrs.get("seconds", float("nan")), 1), **m))
            es_rows.append(hist.assign(fold=k, config=cfg, semilla=0))
            models[(cfg, 0)], curves[(cfg, 0)] = model, curve
            print(f"  val {cfg:22s} sharpe={m['sharpe']:6.2f} ret={m['total_return']:7.2%} trades={m['n_trades']}")
        vdf = pd.DataFrame([r for r in val_rows if r["fold"] == k])
        best_cfg = {alg: vdf[vdf.algoritmo == alg].sort_values("sharpe", ascending=False).config.iloc[0]
                for alg in ("ppo", "dqn")}
        best = best_cfg
        print(f"  seleccionados: {best}")

        # 4. Semillas adicionales con los hiperparámetros congelados
        for alg, cfg in best.items():
            for s in seeds[1:]:
                models[(cfg, s)], curves[(cfg, s)], hist = fit_cached(tr, FEATURES, cfg, s, timesteps, f"fold{k}", va)
                es_rows.append(hist.assign(fold=k, config=cfg, semilla=s))
        training_curve({f"{cfg} s{s}": curves[(cfg, s)] for cfg in best.values() for s in seeds},
                       ART / f"training_curves_fold_{k}.png",
                       f"Fold {k}: recompensa por episodio (PPO y DQN, {len(seeds)} semillas)")

        # 5. Prueba: se toca una vez, con todo congelado
        bench_te = {"btc_bh": buy_and_hold(te), "sp500": sp500_benchmark(sp, te.index)}
        for name, eq in bench_te.items():
            if eq is not None:
                test_rows.append(dict(fold=k, strategy=name, semilla=-1, **metrics(eq)))
        eq_by_alg = {}
        for alg, cfg in best.items():
            res = []
            for s in seeds:
                lg, _ = run_policy(models[(cfg, s)], te, FEATURES)
                m = strategy_metrics(lg, te, bench_te)
                seed_rows.append(dict(fold=k, strategy=alg, config=cfg, semilla=s, **m))
                res.append((m["total_return"], s, lg))
                # sensibilidad: intrabarra con take-profit primero y fuente de datos retrasada una barra
                lg_tp, _ = run_policy(models[(cfg, s)], te, FEATURES, stop_first=False)
                lg_lag, _ = run_policy(models[(cfg, s)], lagged(te, FEATURES), FEATURES)
                sens_rows.append(dict(
                    fold=k, strategy=alg, semilla=s, ret_base=m["total_return"], sharpe_base=m["sharpe"],
                    pct_ambiguas=lg["ambiguous"].mean() if len(lg) else 0.0,
                    ret_tp_primero=metrics(mark_to_market(lg_tp, te))["total_return"],
                    ret_retraso_1barra=metrics(mark_to_market(lg_lag, te))["total_return"],
                    sharpe_retraso_1barra=metrics(mark_to_market(lg_lag, te))["sharpe"]))
            res.sort(key=lambda x: x[0])
            ret_med, s_med, lg_med = res[len(res) // 2]       # semilla mediana como representativa
            eqs = [mark_to_market(r[2], te) for r in res]
            eq_by_alg[alg] = (mark_to_market(lg_med, te), eqs)
            m = strategy_metrics(lg_med, te, bench_te)
            test_rows.append(dict(fold=k, strategy=alg, semilla=s_med, **m))
            if alg == "ppo":
                lg_med = lg_med.assign(fold=k, semilla=s_med, config=cfg)
                lg_med.to_csv(ART / f"trade_log_fold_{k}.csv", index=False)
                all_test_trades.append(lg_med)
                r_agent = eq_by_alg[alg][0].pct_change().dropna()
                r_btc = te["close"].pct_change().reindex(r_agent.index)
                corr_rows.append(dict(fold=k, corr_todas_horas=r_agent.corr(r_btc),
                                      corr_horas_en_posicion=r_agent[r_agent != 0].corr(r_btc[r_agent != 0])))
                win = max_drawdown_window(eq_by_alg[alg][0])
                drawdown_episode(te, lg_med, eq_by_alg[alg][0], win, ART / f"max_drawdown_fold_{k}.png",
                                 f"Fold {k}: periodo de mayor drawdown del agente PPO")
        lo = pd.concat([e for e in eq_by_alg["ppo"][1]], axis=1).min(axis=1)
        hi = pd.concat([e for e in eq_by_alg["ppo"][1]], axis=1).max(axis=1)
        equity_curves({"PPO (semilla mediana)": eq_by_alg["ppo"][0], "DQN (semilla mediana)": eq_by_alg["dqn"][0],
                       "BTC comprar y mantener": bench_te["btc_bh"], "S&P 500": bench_te["sp500"]},
                      ART / f"equity_curves_test_fold_{k}.png", f"Fold {k}: prueba {FOLDS[k]['test'][0][:4]}",
                      band=(lo, hi))

        # 6. Ablación por familia de variables (PPO, mejor config, semilla 0, en VALIDACIÓN)
        cfg = best["ppo"]
        full = vdf[vdf.config == cfg].iloc[0]
        abl_rows.append(dict(fold=k, sin_familia="ninguna (completo)", sharpe_val=full["sharpe"],
                             ret_val=full["total_return"]))
        for fam, cols in FEATURE_FAMILIES.items():
            feats = [f for f in FEATURES if f not in cols]
            model, _, _ = fit_cached(tr, feats, cfg, 0, timesteps, f"fold{k}_sin_{fam}", va)
            lg, _ = run_policy(model, va, feats)
            m = metrics(mark_to_market(lg, va), lg)
            abl_rows.append(dict(fold=k, sin_familia=fam, sharpe_val=m["sharpe"], ret_val=m["total_return"]))
            print(f"  ablación sin {fam:12s} sharpe_val={m['sharpe']:6.2f}")

    # 7. Resúmenes
    for k in folds:
        pd.DataFrame([r for r in val_rows if r["fold"] == k]).to_csv(ART / f"validation_results_fold_{k}.csv", index=False)
    per_fold = pd.DataFrame(test_rows)
    summary = pd.concat([per_fold.assign(nivel="fold"),
                         aggregate(per_fold).assign(nivel="agregado")], ignore_index=True)
    summary.to_csv(ART / "metrics_summary.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(ART / "seed_dispersion.csv", index=False)
    pd.concat(es_rows, ignore_index=True).to_csv(ART / "early_stopping_validation.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(ART / "sensitivity_intrabar_delay.csv", index=False)
    abl = pd.DataFrame(abl_rows)
    abl.to_csv(ART / "ablation.csv", index=False)
    pd.concat(base_rows).to_csv(ART / "baselines_test.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(ART / "correlation_agent_btc.csv", index=False)
    if all_test_trades:
        trades = pd.concat(all_test_trades, ignore_index=True)
        raw = load_dataset()  # variables sin normalizar para interpretar el estado
        worst_trades(trades, raw, FEATURES + ["close"]).to_csv(ART / "worst_trades.csv", index=False)
    ab = abl.groupby("sin_familia")["sharpe_val"].agg(["mean", "std"]).reset_index()
    bar_chart(ab, "sin_familia", "mean", ART / "ablation.png", "Ablación: Sharpe de validación al quitar cada familia",
              "Sharpe (media entre folds)", yerr="std")

    meta = dict(seed=SEED, seeds=seeds, timesteps=timesteps, folds=folds, features=FEATURES,
                versions=library_versions(), python=sys.version.split()[0],
                minutes=round((time.time() - t_start) / 60, 1), sp500_available=sp is not None)
    (ART / "run_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nlisto en {meta['minutes']} min")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="corrida corta de humo (1 fold, 1 semilla)")
    ap.add_argument("--folds", type=int, nargs="*", help="solo estos folds (útil para entrenar en paralelo)")
    args = ap.parse_args()
    main(args.quick, args.folds)

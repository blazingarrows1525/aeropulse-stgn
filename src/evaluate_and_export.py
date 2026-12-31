"""Meta-Stacking Ensemble, Calibration, Fairness Slices, Temporal Drift & Serving Export.

Combines ALL 6 flight-level models (LightGBM, XGBoost GPU, CatBoost GPU,
ResNet-PLR Multi-Task, FT-Transformer, BiGRU-Attention — all fused with
Graph WaveNet ST-GNN!) via strictly out-of-sample Logistic Meta-Learner
fitted on VAL (2024-07..12), then calibrates with Isotonic Regression and
evaluates on the strictly untouched 2025-01..07 TEST SET!
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    ARTIFACTS_DIR,
    FRONTEND_DATA_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RWCITEK_DIR,
)
from src.train_tabular_models import cls_metrics, compute_ece


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def downsample_curve(x: np.ndarray, y: np.ndarray, n: int = 80) -> list[list[float]]:
    if len(x) <= n:
        return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(x, y)]
    idx = np.linspace(0, len(x) - 1, n, dtype=int)
    return [[round(float(x[i]), 4), round(float(y[i]), 4)] for i in idx]


def main() -> None:
    t0 = time.time()
    tab = np.load(PROCESSED_DIR / "oof_tabular_preds.npz")
    dl = np.load(PROCESSED_DIR / "oof_dl_preds.npz")
    y_va = tab["y_val"].astype(np.int32)
    y_te = tab["y_test"].astype(np.int32)

    base_names = ["lightgbm", "xgboost_gpu", "catboost_gpu", "resnet_plr_mt", "ft_transformer", "bigru_attn_seq"]
    va_mat = np.column_stack([
        tab["val_lightgbm"], tab["val_xgboost_gpu"], tab["val_catboost_gpu"],
        dl["val_resnet_plr_mt"], dl["val_ft_transformer"], dl["val_bigru_attn_seq"],
    ])
    te_mat = np.column_stack([
        tab["test_lightgbm"], tab["test_xgboost_gpu"], tab["test_catboost_gpu"],
        dl["test_resnet_plr_mt"], dl["test_ft_transformer"], dl["test_bigru_attn_seq"],
    ])

    # Non-negative simplex weights optimized on VAL log-loss in logit space!
    va_log = logit(va_mat)
    te_log = logit(te_mat)

    def nll(params):
        w = params[:len(base_names)]
        b = params[-1]
        z = np.clip(va_log @ w + b, -15, 15)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -np.mean(y_va * np.log(p) + (1 - y_va) * np.log(1 - p)) + 1e-3 * np.sum(w ** 2)

    init = np.array([1.0 / len(base_names)] * len(base_names) + [0.0])
    bounds = [(0.0, 2.0)] * len(base_names) + [(-2.0, 2.0)]
    res = minimize(nll, init, method="L-BFGS-B", bounds=bounds)
    w_opt = res.x[:len(base_names)]
    b_opt = float(res.x[-1])
    w_norm = w_opt / max(w_opt.sum(), 1e-6)

    vp_ens = 1.0 / (1.0 + np.exp(-np.clip(va_log @ w_opt + b_opt, -15, 15)))
    tp_ens = 1.0 / (1.0 + np.exp(-np.clip(te_log @ w_opt + b_opt, -15, 15)))

    # Isotonic Calibration fit strictly on VAL
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(vp_ens, y_va)
    tp_ens_cal = np.clip(iso.transform(tp_ens), 1e-5, 1 - 1e-5)

    meta_weights = {name: round(float(wn), 4) for name, wn in zip(base_names, w_norm)}
    joblib.dump({"base_names": base_names, "w_raw": w_opt, "bias": b_opt, "w_norm": w_norm, "isotonic": iso}, MODELS_DIR / "meta_ensemble.joblib")

    # Assemble FULL leaderboard JSON!
    tab_res = json.loads((ARTIFACTS_DIR / "tabular_metrics.json").read_text(encoding="utf-8"))
    dl_res = json.loads((ARTIFACTS_DIR / "dl_metrics.json").read_text(encoding="utf-8"))
    aud = json.loads((ARTIFACTS_DIR / "legacy_audit.json").read_text(encoding="utf-8"))

    ens_raw_m = cls_metrics(y_te, tp_ens)
    ens_cal_m = cls_metrics(y_te, tp_ens_cal)

    leaderboard = [
        {"id": "meta_ensemble_calibrated", "name": "AeroPulse Stacking Ensemble (Calibrated)", "family": "Meta-Ensemble (6-Model + ST-GNN)", "horizon": "T-0", **ens_cal_m},
        {"id": "meta_ensemble_raw", "name": "AeroPulse Stacking Ensemble (Logit-Stack)", "family": "Meta-Ensemble (6-Model + ST-GNN)", "horizon": "T-0", **ens_raw_m},
        {"id": "catboost_gpu", "name": "CatBoost GPU (Oblivious Trees + ST-GNN)", "horizon": "T-0", **tab_res["catboost_gpu"]},
        {"id": "xgboost_gpu", "name": "XGBoost GPU (CUDA Hist + ST-GNN)", "horizon": "T-0", **tab_res["xgboost_gpu"]},
        {"id": "lightgbm", "name": "LightGBM (GOSS/Hist + ST-GNN)", "horizon": "T-0", **tab_res["lightgbm"]},
        {"id": "lgbm_no_stgnn", "name": "LightGBM (Ablation: NO ST-GNN)", "horizon": "T-0", **tab_res["lgbm_no_stgnn"]},
        {"id": "ft_transformer", "name": "FT-Transformer (PyTorch AMP)", "horizon": "T-0", **dl_res["ft_transformer"]},
        {"id": "resnet_plr_mt", "name": "ResNet-PLR Multi-Task (PyTorch AMP)", "horizon": "T-0", **dl_res["resnet_plr_mt"]},
        {"id": "bigru_attn_seq", "name": "BiGRU-Attention Weather Seq (PyTorch)", "horizon": "T-0", **dl_res["bigru_attn_seq"]},
        {"id": "lightgbm_t2h_early", "name": "LightGBM (T-2h Early Planning)", "horizon": "T-2h", **tab_res["lightgbm_t2h_early"]},
        {"id": "logreg_t0", "name": "Logistic Regression (Clean T-0 Rich)", "horizon": "T-0", **tab_res["logreg_t0"]},
        {"id": "legacy_clean_2015", "name": "Legacy 2015 LogReg (Leak-Free Audit)", "horizon": "T-0 (2015)", "roc_auc": aud["reproduced_benchmarks"]["honest_leakfree_logreg_2015"]["roc_auc"], "pr_auc": aud["reproduced_benchmarks"]["honest_leakfree_logreg_2015"]["pr_auc"], "log_loss": aud["reproduced_benchmarks"]["honest_leakfree_logreg_2015"]["log_loss"], "f1_opt": aud["reproduced_benchmarks"]["honest_leakfree_logreg_2015"]["f1"], "family": "Legacy Baseline"},
        {"id": "legacy_leaked_2015", "name": "Legacy 2015 LogReg (LEAKED — INVALID)", "horizon": "INVALID", "roc_auc": aud["reproduced_benchmarks"]["legacy_leaked_logreg"]["roc_auc"], "pr_auc": aud["reproduced_benchmarks"]["legacy_leaked_logreg"]["pr_auc"], "log_loss": aud["reproduced_benchmarks"]["legacy_leaked_logreg"]["log_loss"], "f1_opt": aud["reproduced_benchmarks"]["legacy_leaked_logreg"]["f1"], "family": "INVALID (Post-Dep Leakage)"},
        {"id": "task_b_depdelay", "name": "XGBoost Task-B (+Known DepDelay)", "horizon": "T-0 Gate-Hold", **tab_res["xgboost_t0_plus_depdelay_task_b"]},
    ]

    # ROC & PR curves for hero models
    curve_models = {
        "ensemble": tp_ens_cal,
        "catboost": tab["test_catboost_gpu"],
        "xgboost": tab["test_xgboost_gpu"],
        "lightgbm": tab["test_lightgbm"],
        "ft_transformer": dl["test_ft_transformer"],
        "resnet_plr": dl["test_resnet_plr_mt"],
        "bigru_attn": dl["test_bigru_attn_seq"],
        "logreg": tab["test_logreg_t0"],
    }
    roc_curves, pr_curves = {}, {}
    for k, pr in curve_models.items():
        fpr, tpr, _ = roc_curve(y_te, pr)
        prec, rec, _ = precision_recall_curve(y_te, pr)
        roc_curves[k] = downsample_curve(fpr, tpr, 75)
        pr_curves[k] = downsample_curve(rec[::-1], prec[::-1], 75)

    # Reliability (Calibration) curves: raw vs isotonic calibrated!
    def rel_curve(yt, pr, bins=12):
        edges = np.linspace(0.0, 1.0, bins + 1)
        pts = []
        for i in range(bins):
            m = (pr >= edges[i]) & (pr < (edges[i + 1] if i < bins - 1 else 1.01))
            if m.sum() >= 50:
                pts.append({"bin_mean": round(float(pr[m].mean()), 4), "obs_rate": round(float(yt[m].mean()), 4), "n": int(m.sum())})
        return pts

    calibration = {
        "ensemble_raw_ece": ens_raw_m["ece"],
        "ensemble_cal_ece": ens_cal_m["ece"],
        "ensemble_raw_brier": ens_raw_m["brier"],
        "ensemble_cal_brier": ens_cal_m["brier"],
        "raw_bins": rel_curve(y_te, tp_ens),
        "calibrated_bins": rel_curve(y_te, tp_ens_cal),
    }

    # Fairness / Slice Diagnostics on untouched 2025 TEST SET!
    te_df = pd.read_parquet(PROCESSED_DIR / "test_matrix.parquet", columns=[
        "flight_date_local_origin", "month_i", "operating_carrier", "origin_iata",
        "distance_miles", "wx_origin_flight_category_ordinal", "y_del15",
    ])
    te_df["p_ens"] = tp_ens_cal

    def slice_metrics(grp_col: str, top_k: int | None = None):
        rows = []
        for key, g in te_df.groupby(grp_col):
            if len(g) < 300 or g["y_del15"].nunique() < 2:
                continue
            rows.append({
                "slice": str(key),
                "n": int(len(g)),
                "del15_rate": round(float(g["y_del15"].mean()), 4),
                "mean_pred": round(float(g["p_ens"].mean()), 4),
                "roc_auc": round(float(roc_auc_score(g["y_del15"], g["p_ens"])), 4),
                "pr_auc": round(float(average_precision_score(g["y_del15"], g["p_ens"])), 4),
                "brier": round(float(brier_score_loss(g["y_del15"], g["p_ens"])), 4),
            })
        rows.sort(key=lambda r: r["n"], reverse=True)
        return rows[:top_k] if top_k else rows

    fmap = {0: "VFR", 1: "MVFR", 2: "IFR", 3: "LIFR"}
    te_df["wx_cat"] = te_df["wx_origin_flight_category_ordinal"].round().astype(int).map(fmap).fillna("Other")
    te_df["dist_band"] = pd.cut(te_df["distance_miles"], [0, 500, 1000, 1800, 10000], labels=["Short (<500mi)", "Medium (500-1k)", "Long (1k-1.8k)", "Ultra (1.8k+)"]).astype(str)
    te_df["month_lbl"] = te_df["month_i"].map(lambda m: f"2025-{int(m):02d}")

    slices = {
        "by_carrier": slice_metrics("operating_carrier", 15),
        "by_weather": slice_metrics("wx_cat"),
        "by_distance": slice_metrics("dist_band"),
        "by_month_2025": sorted(slice_metrics("month_lbl"), key=lambda r: r["slice"]),
        "by_top_hub": slice_metrics("origin_iata", 15),
    }

    # Cost-threshold optimizer curve (FN=$250 missed connection / EU261 vs FP=$40 proactive hold)
    thresholds = np.linspace(0.05, 0.85, 41)
    cost_curve = []
    for th in thresholds:
        pred = (tp_ens_cal >= th).astype(int)
        fp = float(((pred == 1) & (y_te == 0)).mean())
        fn = float(((pred == 0) & (y_te == 1)).mean())
        tp_r = float(((pred == 1) & (y_te == 1)).mean())
        cost_curve.append({
            "threshold": round(float(th), 3),
            "fp_rate": round(fp, 4),
            "fn_rate": round(fn, 4),
            "tp_rate": round(tp_r, 4),
            "recall": round(tp_r / max(float(y_te.mean()), 1e-5), 4),
            "precision": round(tp_r / max(float(pred.mean()), 1e-5), 4),
        })

    # Compact inference lookup bundle (TE + graph + latest calm/average state for live predictor!)
    con = duckdb.connect()
    p = lambda name: str(PROCESSED_DIR / name).replace("\\", "/")
    inference_tables = {
        "te_carrier": con.execute(f"SELECT operating_carrier, te_carrier_del15 FROM read_parquet('{p('te_carrier.parquet')}')").fetchdf().set_index("operating_carrier")["te_carrier_del15"].round(5).to_dict(),
        "te_origin": con.execute(f"SELECT origin_iata, te_origin_del15 FROM read_parquet('{p('te_origin.parquet')}')").fetchdf().set_index("origin_iata")["te_origin_del15"].round(5).to_dict(),
        "te_dest": con.execute(f"SELECT dest_iata, te_dest_del15 FROM read_parquet('{p('te_dest.parquet')}')").fetchdf().set_index("dest_iata")["te_dest_del15"].round(5).to_dict(),
        "airport_graph": con.execute(f"SELECT iata, pagerank, log_degree FROM read_parquet('{p('airport_graph_features.parquet')}')").fetchdf().set_index("iata").to_dict(orient="index"),
        "top_routes": con.execute(f"SELECT origin_iata, dest_iata, route_volume_share, avg_dist, route_bearing_deg FROM read_parquet('{p('route_graph_features.parquet')}') WHERE flights >= 500").fetchdf().to_dict(orient="records"),
    }
    te_route_df = con.execute(f"SELECT origin_iata, dest_iata, te_route_del15, te_route_mean_arr_delay FROM read_parquet('{p('te_route.parquet')}')").fetchdf()
    inference_tables["te_route"] = {f"{r['origin_iata']}_{r['dest_iata']}": [round(float(r["te_route_del15"]), 4), round(float(r["te_route_mean_arr_delay"]), 2)] for _, r in te_route_df.iterrows()}
    (MODELS_DIR / "inference_lookups.json").write_text(json.dumps(inference_tables), encoding="utf-8")

    # Master benchmark JSON
    benchmark = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta_weights": meta_weights,
        "meta_bias": round(b_opt, 4),
        "best_model": "AeroPulse Stacking Ensemble (Calibrated)",
        "best_roc_auc": ens_cal_m["roc_auc"],
        "best_pr_auc": ens_cal_m["pr_auc"],
        "best_brier": ens_cal_m["brier"],
        "best_ece": ens_cal_m["ece"],
        "test_base_rate": round(float(y_te.mean()), 4),
        "test_n": int(len(y_te)),
        "val_n": int(len(y_va)),
        "stgnn_lift_auc": round(tab_res["lightgbm"]["roc_auc"] - tab_res["lgbm_no_stgnn"]["roc_auc"], 5),
        "stgnn_lift_pr_auc": round(tab_res["lightgbm"]["pr_auc"] - tab_res["lgbm_no_stgnn"]["pr_auc"], 5),
        "leaderboard": leaderboard,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "calibration": calibration,
        "slices": slices,
        "cost_curve": cost_curve,
    }
    (ARTIFACTS_DIR / "full_benchmark.json").write_text(json.dumps(benchmark, indent=2), encoding="utf-8")

    # Mirror ALL frontend static JSON artifacts cleanly to frontend/public/data/
    FRONTEND_DATA_DIR.mkdir(parents=True, exist_ok=True)
    to_copy = [
        "legacy_audit.json", "lakehouse_analytics.json", "graph_stats.json",
        "airports_top100.json", "routes_top260.json", "storm_replays_2025.json",
        "stgnn_metrics.json", "stgnn_learned_adj.json", "stgnn_shockwave_matrix.json",
        "conformal_cqr.json", "shap_global.json", "lgbm_gain_importance.json",
        "ft_transformer_attention.json", "full_benchmark.json", "dataset_splits.json",
    ]
    for fn in to_copy:
        src_p = ARTIFACTS_DIR / fn
        if src_p.exists():
            shutil.copy2(src_p, FRONTEND_DATA_DIR / fn)

    print(f"[EVAL & EXPORT DONE] {time.time()-t0:.1f}s | Ensemble Test AUC={ens_cal_m['roc_auc']} PR-AUC={ens_cal_m['pr_auc']} ECE={ens_cal_m['ece']} | ST-GNN lift={benchmark['stgnn_lift_auc']:+.5f}", flush=True)
    print("Meta-Stacking Weights:", meta_weights)


if __name__ == "__main__":
    main()

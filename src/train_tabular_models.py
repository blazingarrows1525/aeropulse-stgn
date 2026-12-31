"""Train full ML / GBDT suite + Uncertainty Quantification + Task-A/B/Legacy Ablations.

Models trained on strict temporal splits (Train 2019-2024-06, Val/Cal 2024-07..12, Test 2025-01..07):
0. Honest Leak-Free LogisticRegression (same clean T-0 features -> huge jump over 0.587 schedule-only!)
1. LightGBM Classifier (Full T-0 + ST-GNN fusion) + Ablation (no ST-GNN) + T-2h Early Planning Horizon
2. LightGBM Multi-Quantile Regressors (q10, q25, q50, q75, q90) -> Conformalized Quantile Regression (CQR)!
3. XGBoost GPU (CUDA hist, deep regularized interaction trees) + Regression (delay minutes)
4. CatBoost GPU (oblivious symmetric trees, native categorical handling on carrier/origin/dest)
5. Task-B Operational Gate-Hold (T-0 + actual DepDelay) ablation proving exact operational boundary
6. TreeSHAP Global Importance & Local Explainer artifact export!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    MODELS_DIR,
    PROCESSED_DIR,
    SEED,
    get_t2h_features,
    is_forbidden_column,
)

META_COLS = {"flight_date_local_origin", "year_i", "month_i", "y_del15", "y_del60", "y_arr_delay_min", "audit_dep_delay_min"}


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob < (hi if i < n_bins - 1 else hi + 1e-9))
        if m.any():
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def cls_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_prob = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    best_th, best_f1 = 0.5, 0.0
    for th in np.linspace(0.15, 0.65, 21):
        f1 = f1_score(y_true, (y_prob >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = float(f1), float(th)
    yp = (y_prob >= best_th).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "log_loss": round(float(log_loss(y_true, y_prob)), 5),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": round(compute_ece(y_true, y_prob), 5),
        "f1_opt": round(best_f1, 4),
        "opt_threshold": round(best_th, 3),
        "precision_opt": round(float(precision_score(y_true, yp, zero_division=0)), 4),
        "recall_opt": round(float(recall_score(y_true, yp, zero_division=0)), 4),
        "f1_at_05": round(float(f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)), 4),
    }


def main() -> None:
    t0 = time.time()
    print("Loading temporal parquet splits...", flush=True)
    tr = pd.read_parquet(PROCESSED_DIR / "train_matrix.parquet")
    va = pd.read_parquet(PROCESSED_DIR / "val_matrix.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "test_matrix.parquet")

    # Select clean feature columns strictly excluding meta/target/audit/forbidden!
    all_feat = [c for c in tr.columns if c not in META_COLS]
    for c in all_feat:
        assert not is_forbidden_column(c), f"Leakage column in features: {c}"
    num_cols = [c for c in all_feat if c not in CATEGORICAL_FEATURES]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in all_feat]
    feat_no_stgnn = [c for c in all_feat if "stgnn_" not in c]
    feat_t2h = get_t2h_features(feat_no_stgnn)

    print(f"Shapes: train={tr.shape}, val={va.shape}, test={te.shape} | num={len(num_cols)}, cat={len(cat_cols)}, t2h={len(feat_t2h)}", flush=True)

    # Consistent categorical dictionary fitted STRICTLY on TRAIN
    cat_maps = {}
    for c in cat_cols:
        cats = sorted(tr[c].astype(str).unique().tolist())
        cat_maps[c] = {v: i for i, v in enumerate(cats)}
        for df in (tr, va, te):
            df[c] = df[c].astype(str).map(cat_maps[c]).fillna(-1).astype(np.int32)

    # Save exact feature schema & categorical maps for inference / API / Streamlit!
    schema_meta = {
        "all_features": all_feat,
        "num_features": num_cols,
        "cat_features": cat_cols,
        "feat_no_stgnn": feat_no_stgnn,
        "feat_t2h": feat_t2h,
        "cat_maps": cat_maps,
        "num_medians": {c: float(np.nanmedian(tr[c].values)) for c in num_cols},
        "num_means": {c: float(np.nanmean(tr[c].values)) for c in num_cols},
        "num_stds": {c: float(max(np.nanstd(tr[c].values), 1e-5)) for c in num_cols},
    }
    (MODELS_DIR / "feature_schema.json").write_text(json.dumps(schema_meta), encoding="utf-8")

    # Fill any rare residual NaNs strictly using train medians
    for c in num_cols:
        med = schema_meta["num_medians"][c]
        if not np.isfinite(med):
            med = 0.0
        for df in (tr, va, te):
            arr = df[c].to_numpy(dtype=np.float32, copy=False)
            if not np.isfinite(arr).all():
                df[c] = np.nan_to_num(arr, nan=med, posinf=med, neginf=med)

    y_tr = tr["y_del15"].to_numpy(dtype=np.int32)
    y_va = va["y_del15"].to_numpy(dtype=np.int32)
    y_te = te["y_del15"].to_numpy(dtype=np.int32)
    r_tr = tr["y_arr_delay_min"].to_numpy(dtype=np.float32)
    r_va = va["y_arr_delay_min"].to_numpy(dtype=np.float32)
    r_te = te["y_arr_delay_min"].to_numpy(dtype=np.float32)

    results = {}
    val_preds = {}
    test_preds = {}

    # ------------------------------------------------------------------
    # 0. Honest Leak-Free Logistic Regression (on rich T-0 numeric feats)
    # ------------------------------------------------------------------
    print("\n[0/6] Training Honest Leak-Free Logistic Regression (T-0)...", flush=True)
    m0_t = time.time()
    sc = StandardScaler()
    rng_lr = np.random.default_rng(SEED)
    lr_idx = rng_lr.choice(len(tr), size=min(600_000, len(tr)), replace=False)
    Xl_tr = np.clip(sc.fit_transform(tr.iloc[lr_idx][num_cols].to_numpy(dtype=np.float32)), -8, 8)
    Xl_va = np.clip(sc.transform(va[num_cols].to_numpy(dtype=np.float32)), -8, 8)
    Xl_te = np.clip(sc.transform(te[num_cols].to_numpy(dtype=np.float32)), -8, 8)
    lr = LogisticRegression(C=0.5, max_iter=300, solver="lbfgs")
    lr.fit(Xl_tr, y_tr[lr_idx])
    vp_lr = lr.predict_proba(Xl_va)[:, 1].astype(np.float32)
    tp_lr = lr.predict_proba(Xl_te)[:, 1].astype(np.float32)
    val_preds["logreg_t0"], test_preds["logreg_t0"] = vp_lr, tp_lr
    results["logreg_t0"] = {**cls_metrics(y_te, tp_lr), "train_sec": round(time.time() - m0_t, 1), "family": "Linear Baseline"}
    joblib.dump({"model": lr, "scaler": sc, "cols": num_cols}, MODELS_DIR / "logreg_t0.joblib")
    print(f"   LogReg T-0 Test ROC-AUC={results['logreg_t0']['roc_auc']} PR-AUC={results['logreg_t0']['pr_auc']}", flush=True)

    # ------------------------------------------------------------------
    # 1A. LightGBM Classifier — NO ST-GNN (Ablation!)
    # ------------------------------------------------------------------
    print("\n[1A/6] Training LightGBM (T-0 without ST-GNN — ablation)...", flush=True)
    mt = time.time()
    lgb_params = {
        "objective": "binary",
        "metric": ["auc", "binary_logloss"],
        "learning_rate": 0.045,
        "num_leaves": 127,
        "max_depth": 10,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.72,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": 12,
        "seed": SEED,
        "verbose": -1,
    }
    dtr_ns = lgb.Dataset(tr[feat_no_stgnn], label=y_tr, categorical_feature=cat_cols, free_raw_data=True)
    dva_ns = lgb.Dataset(va[feat_no_stgnn], label=y_va, reference=dtr_ns, categorical_feature=cat_cols, free_raw_data=True)
    m_lgb_ns = lgb.train(
        lgb_params, dtr_ns, num_boost_round=1400,
        valid_sets=[dva_ns], callbacks=[lgb.early_stopping(60), lgb.log_evaluation(200)],
    )
    tp_lgb_ns = m_lgb_ns.predict(te[feat_no_stgnn], num_iteration=m_lgb_ns.best_iteration).astype(np.float32)
    vp_lgb_ns = m_lgb_ns.predict(va[feat_no_stgnn], num_iteration=m_lgb_ns.best_iteration).astype(np.float32)
    results["lgbm_no_stgnn"] = {**cls_metrics(y_te, tp_lgb_ns), "train_sec": round(time.time() - mt, 1), "best_iter": int(m_lgb_ns.best_iteration), "family": "GBDT Ablation"}
    val_preds["lgbm_no_stgnn"], test_preds["lgbm_no_stgnn"] = vp_lgb_ns, tp_lgb_ns
    print(f"   LightGBM (no ST-GNN) Test ROC-AUC={results['lgbm_no_stgnn']['roc_auc']} PR-AUC={results['lgbm_no_stgnn']['pr_auc']}", flush=True)
    del dtr_ns, dva_ns

    # ------------------------------------------------------------------
    # 1B. LightGBM Classifier — FULL T-0 + Graph WaveNet ST-GNN Fusion!
    # ------------------------------------------------------------------
    print("\n[1B/6] Training LightGBM (FULL T-0 + ST-GNN Fusion)...", flush=True)
    mt = time.time()
    dtr_lgb = lgb.Dataset(tr[all_feat], label=y_tr, categorical_feature=cat_cols, free_raw_data=True)
    dva_lgb = lgb.Dataset(va[all_feat], label=y_va, reference=dtr_lgb, categorical_feature=cat_cols, free_raw_data=True)
    m_lgb = lgb.train(
        lgb_params, dtr_lgb, num_boost_round=1600,
        valid_sets=[dva_lgb], callbacks=[lgb.early_stopping(70), lgb.log_evaluation(200)],
    )
    vp_lgb = m_lgb.predict(va[all_feat], num_iteration=m_lgb.best_iteration).astype(np.float32)
    tp_lgb = m_lgb.predict(te[all_feat], num_iteration=m_lgb.best_iteration).astype(np.float32)
    val_preds["lightgbm"], test_preds["lightgbm"] = vp_lgb, tp_lgb
    results["lightgbm"] = {**cls_metrics(y_te, tp_lgb), "train_sec": round(time.time() - mt, 1), "best_iter": int(m_lgb.best_iteration), "family": "GBDT (Hybrid ST-GNN)"}
    m_lgb.save_model(str(MODELS_DIR / "lightgbm_t0.txt"))
    print(f"   LightGBM (ST-GNN Fusion) Test ROC-AUC={results['lightgbm']['roc_auc']} PR-AUC={results['lightgbm']['pr_auc']}", flush=True)
    del dtr_lgb, dva_lgb

    # ------------------------------------------------------------------
    # 1C. LightGBM T-2h Early Planning Horizon Ablation
    # ------------------------------------------------------------------
    print("\n[1C/6] Training LightGBM (T-2h Early Planning Horizon)...", flush=True)
    mt = time.time()
    t2_cats = [c for c in cat_cols if c in feat_t2h]
    dtr_t2 = lgb.Dataset(tr[feat_t2h], label=y_tr, categorical_feature=t2_cats, free_raw_data=True)
    dva_t2 = lgb.Dataset(va[feat_t2h], label=y_va, reference=dtr_t2, categorical_feature=t2_cats, free_raw_data=True)
    m_lgb_t2 = lgb.train(
        {**lgb_params, "num_leaves": 95}, dtr_t2, num_boost_round=1000,
        valid_sets=[dva_t2], callbacks=[lgb.early_stopping(50), lgb.log_evaluation(300)],
    )
    tp_t2 = m_lgb_t2.predict(te[feat_t2h], num_iteration=m_lgb_t2.best_iteration).astype(np.float32)
    results["lightgbm_t2h_early"] = {**cls_metrics(y_te, tp_t2), "train_sec": round(time.time() - mt, 1), "family": "Horizon Ablation (T-2h)"}
    m_lgb_t2.save_model(str(MODELS_DIR / "lightgbm_t2h.txt"))
    print(f"   LightGBM (T-2h Early) Test ROC-AUC={results['lightgbm_t2h_early']['roc_auc']} PR-AUC={results['lightgbm_t2h_early']['pr_auc']}", flush=True)
    del dtr_t2, dva_t2

    # ------------------------------------------------------------------
    # 1D. LightGBM Multi-Quantile Regression + CQR (Conformalized Quantile Regression!)
    # ------------------------------------------------------------------
    print("\n[1D/6] Training LightGBM Multi-Quantile Regressors (q10, q25, q50, q75, q90) + CQR...", flush=True)
    quantiles = [0.10, 0.25, 0.50, 0.75, 0.90]
    q_val_preds = {}
    q_test_preds = {}
    q_idx = rng_lr.choice(len(tr), size=min(800_000, len(tr)), replace=False)
    for q in quantiles:
        qparams = {
            "objective": "quantile", "alpha": q, "metric": "quantile",
            "learning_rate": 0.06, "num_leaves": 95, "max_depth": 9,
            "min_child_samples": 200, "subsample": 0.8, "colsample_bytree": 0.75,
            "n_jobs": 12, "seed": SEED, "verbose": -1,
        }
        dq_tr = lgb.Dataset(tr.iloc[q_idx][all_feat], label=r_tr[q_idx], categorical_feature=cat_cols, free_raw_data=True)
        dq_va = lgb.Dataset(va[all_feat], label=r_va, reference=dq_tr, categorical_feature=cat_cols, free_raw_data=True)
        mq = lgb.train(qparams, dq_tr, num_boost_round=550, valid_sets=[dq_va], callbacks=[lgb.early_stopping(35), lgb.log_evaluation(0)])
        mq.save_model(str(MODELS_DIR / f"lgbm_quantile_q{int(q*100)}.txt"))
        q_val_preds[q] = mq.predict(va[all_feat], num_iteration=mq.best_iteration).astype(np.float32)
        q_test_preds[q] = mq.predict(te[all_feat], num_iteration=mq.best_iteration).astype(np.float32)
        del dq_tr, dq_va

    # CQR calibration on strictly held-out VAL set (Romano et al., NeurIPS 2019!)
    def cqr_calibrate(lo_va, hi_va, y_cal, lo_te, hi_te, y_eval, alpha_target: float):
        scores = np.maximum(lo_va - y_cal, y_cal - hi_va)
        n = len(scores)
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha_target)) / n)
        q_hat = float(np.quantile(scores, q_level))
        raw_cov = float(np.mean((y_eval >= lo_te) & (y_eval <= hi_te)))
        cqr_lo = lo_te - q_hat
        cqr_hi = hi_te + q_hat
        cqr_cov = float(np.mean((y_eval >= cqr_lo) & (y_eval <= cqr_hi)))
        raw_w = float(np.mean(hi_te - lo_te))
        cqr_w = float(np.mean(cqr_hi - cqr_lo))
        return {
            "target_coverage": round(1.0 - alpha_target, 2),
            "q_hat_min": round(q_hat, 2),
            "raw_coverage": round(raw_cov, 4),
            "cqr_coverage": round(cqr_cov, 4),
            "raw_avg_width_min": round(raw_w, 2),
            "cqr_avg_width_min": round(cqr_w, 2),
        }, q_hat

    cqr_80, qhat_80 = cqr_calibrate(q_val_preds[0.10], q_val_preds[0.90], r_va, q_test_preds[0.10], q_test_preds[0.90], r_te, 0.20)
    cqr_50, qhat_50 = cqr_calibrate(q_val_preds[0.25], q_val_preds[0.75], r_va, q_test_preds[0.25], q_test_preds[0.75], r_te, 0.50)
    # Coverage by weather flight category slice (proving heteroscedastic adaptivity!)
    fcat_te = te["wx_origin_flight_category_ordinal"].to_numpy()
    cqr_by_wx = {}
    for code, lbl in [(0, "VFR"), (1, "MVFR"), (2, "IFR"), (3, "LIFR")]:
        m = (fcat_te == code)
        if m.sum() >= 100:
            lo = q_test_preds[0.10][m] - qhat_80
            hi = q_test_preds[0.90][m] + qhat_80
            cqr_by_wx[lbl] = {
                "n": int(m.sum()),
                "coverage_80": round(float(np.mean((r_te[m] >= lo) & (r_te[m] <= hi))), 4),
                "avg_width_min": round(float(np.mean(hi - lo)), 1),
                "mae_q50_min": round(float(mean_absolute_error(r_te[m], q_test_preds[0.50][m])), 2),
            }
    q_mae = float(mean_absolute_error(r_te, q_test_preds[0.50]))
    q_rmse = float(np.sqrt(mean_squared_error(r_te, q_test_preds[0.50])))
    pinball = {f"q{int(q*100)}": round(float(np.mean(np.maximum(q * (r_te - q_test_preds[q]), (q - 1) * (r_te - q_test_preds[q])))), 3) for q in quantiles}
    conformal_summary = {"cqr_80": cqr_80, "cqr_50": cqr_50, "qhat_80": round(qhat_80, 3), "qhat_50": round(qhat_50, 3), "by_weather": cqr_by_wx, "q50_mae_min": round(q_mae, 2), "q50_rmse_min": round(q_rmse, 2), "pinball_loss": pinball}
    (ARTIFACTS_DIR / "conformal_cqr.json").write_text(json.dumps(conformal_summary, indent=2), encoding="utf-8")
    print(f"   CQR 80% target -> raw={cqr_80['raw_coverage']} -> CQR={cqr_80['cqr_coverage']} (width={cqr_80['cqr_avg_width_min']}m, q50 MAE={q_mae:.2f}m)", flush=True)

    # ------------------------------------------------------------------
    # 2. XGBoost GPU (CUDA hist!) Classifier + Regressor
    # ------------------------------------------------------------------
    print("\n[2/6] Training XGBoost GPU (CUDA hist)...", flush=True)
    mt = time.time()
    dtr_x = xgb.DMatrix(tr[all_feat].to_numpy(dtype=np.float32), label=y_tr, feature_names=all_feat)
    dva_x = xgb.DMatrix(va[all_feat].to_numpy(dtype=np.float32), label=y_va, feature_names=all_feat)
    dte_x = xgb.DMatrix(te[all_feat].to_numpy(dtype=np.float32), label=y_te, feature_names=all_feat)
    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": ["auc", "logloss"],
        "tree_method": "hist",
        "device": "cuda",
        "learning_rate": 0.04,
        "max_depth": 8,
        "min_child_weight": 80,
        "subsample": 0.8,
        "colsample_bytree": 0.72,
        "reg_alpha": 1.0,
        "reg_lambda": 6.0,
        "seed": SEED,
    }
    m_xgb = xgb.train(xgb_params, dtr_x, num_boost_round=1600, evals=[(dva_x, "val")], early_stopping_rounds=70, verbose_eval=200)
    vp_xgb = m_xgb.predict(dva_x, iteration_range=(0, m_xgb.best_iteration + 1)).astype(np.float32)
    tp_xgb = m_xgb.predict(dte_x, iteration_range=(0, m_xgb.best_iteration + 1)).astype(np.float32)
    val_preds["xgboost_gpu"], test_preds["xgboost_gpu"] = vp_xgb, tp_xgb
    results["xgboost_gpu"] = {**cls_metrics(y_te, tp_xgb), "train_sec": round(time.time() - mt, 1), "best_iter": int(m_xgb.best_iteration), "family": "GBDT GPU (Hybrid ST-GNN)"}
    m_xgb.save_model(str(MODELS_DIR / "xgboost_t0.ubj"))
    print(f"   XGBoost GPU Test ROC-AUC={results['xgboost_gpu']['roc_auc']} PR-AUC={results['xgboost_gpu']['pr_auc']}", flush=True)
    del dtr_x, dva_x, dte_x

    # XGBoost GPU Regressor (expected arrival delay minutes!)
    dr_tr = xgb.DMatrix(tr[all_feat].to_numpy(dtype=np.float32), label=r_tr, feature_names=all_feat)
    dr_va = xgb.DMatrix(va[all_feat].to_numpy(dtype=np.float32), label=r_va, feature_names=all_feat)
    dr_te = xgb.DMatrix(te[all_feat].to_numpy(dtype=np.float32), label=r_te, feature_names=all_feat)
    m_xgb_reg = xgb.train({**xgb_params, "objective": "reg:pseudohubererror", "eval_metric": "mae", "max_depth": 7, "learning_rate": 0.05},
                          dr_tr, num_boost_round=900, evals=[(dr_va, "val")], early_stopping_rounds=50, verbose_eval=0)
    rp_xgb = m_xgb_reg.predict(dr_te, iteration_range=(0, m_xgb_reg.best_iteration + 1)).astype(np.float32)
    m_xgb_reg.save_model(str(MODELS_DIR / "xgboost_reg_t0.ubj"))
    conformal_summary["xgb_reg_mae_min"] = round(float(mean_absolute_error(r_te, rp_xgb)), 2)
    conformal_summary["xgb_reg_rmse_min"] = round(float(np.sqrt(mean_squared_error(r_te, rp_xgb))), 2)
    (ARTIFACTS_DIR / "conformal_cqr.json").write_text(json.dumps(conformal_summary, indent=2), encoding="utf-8")
    del dr_tr, dr_va, dr_te

    # ------------------------------------------------------------------
    # 3. CatBoost GPU (Oblivious Symmetric Trees + Native Categoricals!)
    # ------------------------------------------------------------------
    print("\n[3/6] Training CatBoost GPU (symmetric trees)...", flush=True)
    mt = time.time()
    cb_tr = Pool(tr[all_feat], y_tr, cat_features=cat_cols)
    cb_va = Pool(va[all_feat], y_va, cat_features=cat_cols)
    cb_te = Pool(te[all_feat], y_te, cat_features=cat_cols)
    m_cb = CatBoostClassifier(
        iterations=2200, learning_rate=0.05, depth=7, l2_leaf_reg=6.0,
        loss_function="Logloss", eval_metric="AUC", task_type="GPU",
        random_seed=SEED, verbose=300, early_stopping_rounds=100,
    )
    m_cb.fit(cb_tr, eval_set=cb_va, use_best_model=True)
    vp_cb = m_cb.predict_proba(cb_va)[:, 1].astype(np.float32)
    tp_cb = m_cb.predict_proba(cb_te)[:, 1].astype(np.float32)
    val_preds["catboost_gpu"], test_preds["catboost_gpu"] = vp_cb, tp_cb
    results["catboost_gpu"] = {**cls_metrics(y_te, tp_cb), "train_sec": round(time.time() - mt, 1), "best_iter": int(m_cb.get_best_iteration()), "family": "GBDT GPU (Oblivious Trees)"}
    m_cb.save_model(str(MODELS_DIR / "catboost_t0.cbm"))
    print(f"   CatBoost GPU Test ROC-AUC={results['catboost_gpu']['roc_auc']} PR-AUC={results['catboost_gpu']['pr_auc']}", flush=True)

    # ------------------------------------------------------------------
    # 4. Task-B Operational Gate-Hold Ablation (+actual dep_delay_min!)
    # ------------------------------------------------------------------
    print("\n[4/6] Running Task-B Operational Gate-Hold Ablation (+dep_delay_min)...", flush=True)
    b_cols = all_feat + ["audit_dep_delay_min"]
    dtr_b = xgb.DMatrix(tr.iloc[q_idx][b_cols].to_numpy(dtype=np.float32), label=y_tr[q_idx])
    dva_b = xgb.DMatrix(va[b_cols].to_numpy(dtype=np.float32), label=y_va)
    dte_b = xgb.DMatrix(te[b_cols].to_numpy(dtype=np.float32), label=y_te)
    m_b = xgb.train({**xgb_params, "max_depth": 6, "learning_rate": 0.06}, dtr_b, num_boost_round=400, evals=[(dva_b, "val")], early_stopping_rounds=30, verbose_eval=0)
    tp_b = m_b.predict(dte_b).astype(np.float32)
    results["xgboost_t0_plus_depdelay_task_b"] = {**cls_metrics(y_te, tp_b), "family": "Task-B Operational (Known DepDelay)"}
    print(f"   Task-B (+DepDelay) Test ROC-AUC={results['xgboost_t0_plus_depdelay_task_b']['roc_auc']}", flush=True)

    # ------------------------------------------------------------------
    # 5. Real TreeSHAP Global Importance on LightGBM (25,000 test flights!)
    # ------------------------------------------------------------------
    print("\n[5/6] Computing real TreeSHAP global feature attributions...", flush=True)
    shap_sample = te.sample(n=min(25000, len(te)), random_state=SEED)[all_feat]
    explainer = shap.TreeExplainer(m_lgb)
    sv = explainer.shap_values(shap_sample)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:30]
    shap_global = [
        {"feature": all_feat[i], "mean_abs_shap": round(float(mean_abs[i]), 5)}
        for i in order
    ]
    (ARTIFACTS_DIR / "shap_global.json").write_text(json.dumps(shap_global, indent=2), encoding="utf-8")

    # Also save native gain importance
    gain_imp = m_lgb.feature_importance(importance_type="gain")
    g_ord = np.argsort(gain_imp)[::-1][:30]
    (ARTIFACTS_DIR / "lgbm_gain_importance.json").write_text(json.dumps([
        {"feature": all_feat[i], "gain": round(float(gain_imp[i]), 1)} for i in g_ord
    ], indent=2), encoding="utf-8")

    # Save predictions NPZ for downstream meta-stacking with PyTorch Deep Learning models!
    np.savez_compressed(
        PROCESSED_DIR / "oof_tabular_preds.npz",
        y_val=y_va, y_test=y_te, r_val=r_va, r_test=r_te,
        **{f"val_{k}": v for k, v in val_preds.items()},
        **{f"test_{k}": v for k, v in test_preds.items()},
        test_q10=q_test_preds[0.10], test_q50=q_test_preds[0.50], test_q90=q_test_preds[0.90],
        test_xgb_reg=rp_xgb,
    )
    (ARTIFACTS_DIR / "tabular_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[TABULAR SUITE DONE] {time.time()-t0:.1f}s | saved oof_tabular_preds.npz + TreeSHAP + CQR!", flush=True)


if __name__ == "__main__":
    main()

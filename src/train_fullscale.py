"""Full-scale training: 12M flights streamed to the GPU, plus the honest re-scoring.

Stages (each saves as soon as it finishes, so a later failure loses nothing):
  xgb_full    same hyper-parameters as the 1.6M baseline, 7.5x the rows
  xgb_deep    deeper trees that only pay off at this row count
  t2h         two-hours-out model without any prior-leg or rolling-window leakage
  serve       only inputs the live API can observe: probability, quantiles, linear baseline
  calibrate   Platt scaling of the served probability on validation
  resnet      ResNet-PLR streamed over every row
  stack       non-negative logit stack fitted on validation, scored once on 2025

Every score is reported twice: on all test flights, and on the flights whose
inbound aircraft had already landed. When it has not landed by departure time the
flight is late about 88% of the time, which flatters any overall number.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.config import ARTIFACTS_DIR, MODELS_DIR, PROCESSED_DIR, SEED, SERVE_FEATURES, get_t2h_features
from src.train_tabular_models import compute_ece

FULL = PROCESSED_DIR / "train_matrix_full.parquet"
OUT = ARTIFACTS_DIR / "fullscale_metrics.json"
OOF = PROCESSED_DIR / "oof_fullscale_preds.npz"
QUANTS = [0.10, 0.25, 0.50, 0.75, 0.90]

schema = json.loads((MODELS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
ALL = schema["all_features"]
CATS = schema["cat_maps"]
MED = schema["num_medians"]


def encode(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    out = np.empty((len(df), len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        if c in CATS:
            out[:, j] = df[c].astype(str).map(CATS[c]).fillna(-1).to_numpy(np.float32)
        else:
            v = df[c].to_numpy(np.float32)
            out[:, j] = np.nan_to_num(v, nan=MED[c], posinf=MED[c], neginf=MED[c])
    return out


class ParquetIter(xgb.DataIter):
    def __init__(self, cols: list[str], label: str):
        self.cols, self.label, self.pf, self.it = cols, label, pq.ParquetFile(FULL), None
        super().__init__()

    def reset(self) -> None:
        self.it = self.pf.iter_batches(400_000, columns=[*self.cols, self.label])

    def next(self, input_data) -> bool:
        b = next(self.it, None)
        if b is None:
            return False
        df = b.to_pandas()
        input_data(data=encode(df, self.cols), label=df[self.label].to_numpy(np.float32), feature_names=self.cols)
        return True


def scores(y: np.ndarray, p: np.ndarray, landed: np.ndarray, yv: np.ndarray, pv: np.ndarray) -> dict:
    p, pv = np.clip(p, 1e-6, 1 - 1e-6), np.clip(pv, 1e-6, 1 - 1e-6)
    grid = np.linspace(0.1, 0.7, 61)
    th = float(grid[int(np.argmax([f1_score(yv, pv >= t) for t in grid]))])  # chosen on validation
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "pr_auc": round(float(average_precision_score(y, p)), 5),
        "log_loss": round(float(log_loss(y, p)), 5),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "ece": round(compute_ece(y, p), 5),
        "f1_val_threshold": round(float(f1_score(y, p >= th)), 4),
        "val_threshold": round(th, 3),
        "roc_auc_inbound_landed": round(float(roc_auc_score(y[landed], p[landed])), 5),
        "pr_auc_inbound_landed": round(float(average_precision_score(y[landed], p[landed])), 5),
    }


def main(stages: list[str]) -> None:
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    oof = dict(np.load(OOF)) if OOF.exists() else {}
    va = pd.read_parquet(PROCESSED_DIR / "val_matrix.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "test_matrix.parquet")
    yv, yt = va.y_del15.to_numpy(np.int32), te.y_del15.to_numpy(np.int32)
    landed = te.prior_leg_available.to_numpy() > 0.5
    n_rows = pq.ParquetFile(FULL).metadata.num_rows
    res["data"] = {
        "train_rows": n_rows, "val_rows": len(va), "test_rows": len(te),
        "inbound_not_landed_share": round(float(1 - landed.mean()), 4),
        "late_rate_inbound_not_landed": round(float(yt[~landed].mean()), 4),
        "late_rate_inbound_landed": round(float(yt[landed].mean()), 4),
    }

    def save() -> None:
        OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
        np.savez_compressed(OOF, **oof)

    def record(key: str, pv: np.ndarray, pt: np.ndarray, **extra) -> None:
        res[key] = {**scores(yt, pt, landed, yv, pv), **extra}
        oof[f"val_{key}"], oof[f"test_{key}"] = pv.astype(np.float32), pt.astype(np.float32)
        save()
        print(f"[{key}] {json.dumps(res[key])}", flush=True)

    base = {
        "tree_method": "hist", "device": "cuda", "learning_rate": 0.04, "max_depth": 8,
        "min_child_weight": 80, "subsample": 0.8, "colsample_bytree": 0.72,
        "reg_alpha": 1.0, "reg_lambda": 6.0, "seed": SEED,
    }
    binary = {**base, "objective": "binary:logistic", "eval_metric": "auc"}

    def fit(cols, params, rounds, name, label="y_del15", stop=70):
        t = time.time()
        dtr = xgb.QuantileDMatrix(ParquetIter(cols, label), max_bin=256)
        dva = xgb.QuantileDMatrix(encode(va, cols), label=va[label].to_numpy(np.float32), feature_names=cols, ref=dtr)
        m = xgb.train(params, dtr, rounds, [(dva, "val")], early_stopping_rounds=stop, verbose_eval=200)
        m = m[: m.best_iteration + 1]
        m.save_model(str(MODELS_DIR / f"{name}.ubj"))
        print(f"   {name}: {m.num_boosted_rounds()} rounds, {time.time() - t:.0f}s", flush=True)
        return m, round(time.time() - t, 1)

    def pred(m, df, cols):
        return m.predict(xgb.DMatrix(encode(df, cols), feature_names=cols))

    if "xgb_full" in stages:
        m, s = fit(ALL, binary, 3000, "xgboost_full")
        record("xgb_full", pred(m, va, ALL), pred(m, te, ALL), train_rows=n_rows, rounds=m.num_boosted_rounds(), train_sec=s)

    if "xgb_deep" in stages:
        m, s = fit(ALL, {**binary, "max_depth": 11, "min_child_weight": 300, "learning_rate": 0.03, "colsample_bytree": 0.5}, 3000, "xgboost_full_deep")
        record("xgb_deep", pred(m, va, ALL), pred(m, te, ALL), train_rows=n_rows, rounds=m.num_boosted_rounds(), train_sec=s)

    if "t2h" in stages:
        cols = get_t2h_features(ALL)
        assert not any("prior_leg" in c or "_roll_" in c or "stgnn" in c for c in cols)
        m, s = fit(cols, binary, 2000, "xgboost_t2h")
        record("t2h", pred(m, va, cols), pred(m, te, cols), train_rows=n_rows, rounds=m.num_boosted_rounds(), train_sec=s, n_features=len(cols))

    if "serve" in stages:
        cols = SERVE_FEATURES
        m, s = fit(cols, binary, 2000, "serve_xgb")
        xv, xt = pred(m, va, cols), pred(m, te, cols)
        record("serve_xgb", xv, xt, train_rows=n_rows, rounds=m.num_boosted_rounds(), train_sec=s)

        qm, s = fit(cols, {**base, "objective": "reg:quantileerror", "quantile_alpha": np.array(QUANTS), "max_depth": 6, "learning_rate": 0.08}, 400, "serve_quantiles", label="y_arr_delay_min", stop=30)
        qv, qt = np.sort(pred(qm, va, cols), axis=1), np.sort(pred(qm, te, cols), axis=1)
        rv, rt = va.y_arr_delay_min.to_numpy(), te.y_arr_delay_min.to_numpy()
        res["serve_intervals"] = {"train_sec": s, "median_mae_min": round(float(np.abs(rt - qt[:, 2]).mean()), 2)}
        for lab, lo, hi, cov in (("80", 0, 4, 0.8), ("50", 1, 3, 0.5)):
            e = np.maximum(qv[:, lo] - rv, rv - qv[:, hi])
            q = float(np.quantile(e, min(1.0, np.ceil((len(e) + 1) * cov) / len(e))))
            hit = (rt >= qt[:, lo] - q) & (rt <= qt[:, hi] + q)
            res["serve_intervals"][f"qhat_{lab}"] = round(q, 3)
            res["serve_intervals"][f"coverage_{lab}"] = round(float(hit.mean()), 4)
            res["serve_intervals"][f"width_{lab}_min"] = round(float((qt[:, hi] - qt[:, lo] + 2 * q).mean()), 1)
        save()

        tr = pd.read_parquet(PROCESSED_DIR / "train_matrix.parquet", columns=[*cols, "y_del15"])
        Xtr, ytr = encode(tr, cols), tr.y_del15.to_numpy(np.int32)
        del tr
        nums = [i for i, c in enumerate(cols) if c not in CATS]
        sc = StandardScaler().fit(Xtr[:, nums])
        lr = LogisticRegression(C=0.5, max_iter=300).fit(np.clip(sc.transform(Xtr[:400_000, nums]), -8, 8), ytr[:400_000])
        f = lambda d: lr.predict_proba(np.clip(sc.transform(encode(d, cols)[:, nums]), -8, 8))[:, 1]
        record("serve_logreg", f(va), f(te), train_rows=400_000)

    if "calibrate" in stages:  # Platt scaling on validation; the only step between trees and the page
        L = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        xv, xt = oof["val_serve_xgb"], oof["test_serve_xgb"]
        cal = LogisticRegression(C=1e3).fit(L(xv)[:, None], yv)
        res["serve_calibration"] = {"slope": round(float(cal.coef_[0, 0]), 4), "bias": round(float(cal.intercept_[0]), 4)}
        for k in ("serve_blend_weights", "serve_lgbm", "serve_blend"):
            res.pop(k, None)
        record("serve", cal.predict_proba(L(xv)[:, None])[:, 1], cal.predict_proba(L(xt)[:, None])[:, 1], train_rows=n_rows)

    if "resnet" in stages:
        import torch
        import torch.nn.functional as F
        from src.train_deep_learning import ResNetPLRMultiTask

        torch.manual_seed(SEED)
        num, cat = schema["num_features"], schema["cat_features"]
        mu = torch.tensor([schema["num_means"][c] for c in num]).cuda()
        sd = torch.tensor([schema["num_stds"][c] for c in num]).cuda()
        net = ResNetPLRMultiTask(len(num), [len(CATS[c]) for c in cat], d_model=384, n_blocks=5, dropout=0.1).cuda()
        pf = pq.ParquetFile(FULL)
        groups, epochs, bs = np.arange(pf.num_row_groups), 3, 4096
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=epochs * (n_rows // bs + 200), pct_start=0.1)
        amp, rng, t = torch.amp.GradScaler("cuda"), np.random.default_rng(SEED), time.time()

        def prep(df):
            x = torch.from_numpy(encode(df, num)).cuda()
            return ((x - mu) / sd).clamp(-6, 6), torch.from_numpy(encode(df, cat).astype(np.int64)).cuda() + 1

        def infer(df):
            net.eval(); out = []
            with torch.no_grad(), torch.amp.autocast("cuda"):
                for i in range(0, len(df), 50_000):
                    out.append(torch.sigmoid(net(*prep(df.iloc[i:i + 50_000]))[0].float()).cpu().numpy())
            return np.concatenate(out)

        best, keep = 0.0, None
        for ep in range(epochs):
            net.train(); rng.shuffle(groups)
            for g in range(0, len(groups), 4):  # shuffle inside pools of four random row groups
                df = pf.read_row_groups(groups[g:g + 4].tolist(), columns=[*num, *cat, "y_del15", "y_del60", "y_arr_delay_min"]).to_pandas()
                xn, xc = prep(df)
                y15, y60 = (torch.from_numpy(df[c].to_numpy(np.float32)).cuda() for c in ("y_del15", "y_del60"))
                yr = torch.from_numpy(df.y_arr_delay_min.to_numpy(np.float32)).cuda() / 60
                perm = torch.randperm(len(df), device="cuda")
                for i in range(0, len(df) - 256, bs):
                    b = perm[i:i + bs]
                    with torch.amp.autocast("cuda"):
                        a, c, r, _ = net(xn[b], xc[b])
                        loss = F.binary_cross_entropy_with_logits(a, y15[b]) + 0.3 * F.binary_cross_entropy_with_logits(c, y60[b]) + 0.15 * F.smooth_l1_loss(r, yr[b])
                    opt.zero_grad(set_to_none=True)
                    amp.scale(loss).backward(); amp.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    amp.step(opt); amp.update(); sched.step()
            auc = roc_auc_score(yv, infer(va))
            print(f"   resnet epoch {ep + 1}/{epochs} val AUC {auc:.5f} {time.time() - t:.0f}s", flush=True)
            if auc > best:
                best, keep = auc, {k: v.cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(keep); torch.save(keep, MODELS_DIR / "resnet_plr_full.pt")
        record("resnet_full", infer(va), infer(te), train_rows=n_rows, train_sec=round(time.time() - t, 1), num_params=sum(p.numel() for p in net.parameters()))

    if "stack" in stages:
        L = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        pool = {k: oof[k] for k in oof if k.split("_", 1)[1] in ("xgb_full", "xgb_deep", "resnet_full")}
        for f in ("oof_tabular_preds.npz", "oof_dl_preds.npz", "oof_nextgen_dl_preds.npz"):
            z = np.load(PROCESSED_DIR / f)
            pool.update({k: z[k] for k in z.files if k.startswith(("val_", "test_")) and f"val_{k.split('_', 1)[1]}" in z.files and z[k].ndim == 1})
        names = sorted({k[4:] for k in pool if k.startswith("val_") and len(pool[k]) == len(yv) and "logreg" not in k and "no_stgnn" not in k and "60" not in k and "reg" not in k})
        V, T = np.stack([L(pool[f"val_{n}"]) for n in names], 1), np.stack([L(pool[f"test_{n}"]) for n in names], 1)

        def nll(w):
            z = V @ w[:-1] + w[-1]; p = 1 / (1 + np.exp(-z)); g = p - yv
            return float(np.mean(np.logaddexp(0, z) - yv * z)), np.r_[V.T @ g, g.sum()] / len(yv)

        w = minimize(nll, np.r_[np.full(len(names), 1 / len(names)), 0], jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(names) + [(None, None)]).x
        sig = lambda z: 1 / (1 + np.exp(-z))
        record("stack_full", sig(V @ w[:-1] + w[-1]), sig(T @ w[:-1] + w[-1]), weights={n: round(float(x), 4) for n, x in zip(names, w)}, bias=round(float(w[-1]), 4))
        # Same code path on the previous generation, so the comparison is like for like.
        for old in ("xgboost_gpu", "lightgbm", "ft_transformer"):
            if f"val_{old}" in pool:
                record(f"prev_{old}", pool[f"val_{old}"], pool[f"test_{old}"], train_rows=1_600_000 if old != "ft_transformer" else 1_000_000)


if __name__ == "__main__":
    main(sys.argv[1:] or ["xgb_full", "xgb_deep", "t2h", "serve", "calibrate", "resnet", "stack"])

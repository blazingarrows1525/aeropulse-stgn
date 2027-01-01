"""GPU-Extensive 12M-Flight Model Zoo on RTX 3060 (CUDA AMP, row-group streamed).

Scales previously small-sample (1.0M-1.6M) deep & tree architectures up to ALL 12,000,000
flights in data/processed/train_matrix_full.parquet (strictly zero leakage, temporal split):

  xgb_lossguide   XGBoost CUDA leaf-wise (grow_policy='lossguide', max_leaves=511, max_bin=512)
  catboost_full   CatBoost GPU oblivious symmetric trees (depth=8, 5M hash-sampled rows for 6GB VRAM)
  dcnv2_moe_full  DCNv2 Mixture-of-Experts (5 low-rank MoE cross layers x 4 experts + PLR + SwiGLU deep)
  tabm_full       TabM (ICLR 2025, Yandex Research) k=32 BatchEnsemble + LinearReLU numeric embeddings
  ft_full         FT-Transformer (d_token=128, 8 heads, 4 layers + categorical tokens + attn export)
  serve_upgrade   Deeper + lossguide XGBoost on SERVE_FEATURES ONLY (checks if live API improves)
  stack_v5        Non-negative logit meta-stack over ALL full-scale 12M + prior zoo models

Every model reports BOTH overall 2025 test metrics AND inbound-landed (the harder 93%).
Each stage saves immediately to models/, data/processed/oof_gpu_zoo.npz, and artifacts/gpu_zoo_metrics.json.
"""
from __future__ import annotations

import gc
import json
import math
import shutil
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, roc_auc_score

from src.config import ARTIFACTS_DIR, FRONTEND_DATA_DIR, MODELS_DIR, PROCESSED_DIR, SEED, SERVE_FEATURES
from src.train_deep_learning import FTTransformer, PeriodicEmbeddings, SwiGLUResBlock, build_semantic_groups
from src.train_tabular_models import compute_ece

FULL = PROCESSED_DIR / "train_matrix_full.parquet"
OUT = ARTIFACTS_DIR / "gpu_zoo_metrics.json"
OOF = PROCESSED_DIR / "oof_gpu_zoo.npz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

schema = json.loads((MODELS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
ALL = schema["all_features"]
NUM = schema["num_features"]
CAT = schema["cat_features"]
CATS = schema["cat_maps"]
MED = schema["num_medians"]
MU = np.array([schema["num_means"][c] for c in NUM], dtype=np.float32)
SD = np.maximum(np.array([schema["num_stds"][c] for c in NUM], dtype=np.float32), 1e-6)


def encode_cols(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    out = np.empty((len(df), len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        if c in CATS:
            out[:, j] = df[c].astype(str).map(CATS[c]).fillna(-1).to_numpy(np.float32)
        else:
            v = df[c].to_numpy(np.float32)
            out[:, j] = np.nan_to_num(v, nan=MED[c], posinf=MED[c], neginf=MED[c])
    return out


class ParquetIter(xgb.DataIter):
    def __init__(self, cols: list[str], label: str = "y_del15"):
        self.cols, self.label, self.pf, self.it = cols, label, pq.ParquetFile(FULL), None
        super().__init__()

    def reset(self) -> None:
        self.it = self.pf.iter_batches(350_000, columns=[*self.cols, self.label])

    def next(self, input_data) -> bool:
        b = next(self.it, None)
        if b is None:
            return False
        df = b.to_pandas()
        input_data(data=encode_cols(df, self.cols), label=df[self.label].to_numpy(np.float32), feature_names=self.cols)
        return True


def score_all(y: np.ndarray, p: np.ndarray, landed: np.ndarray, yv: np.ndarray, pv: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    pv = np.clip(pv, 1e-6, 1 - 1e-6)
    grid = np.linspace(0.1, 0.7, 61)
    th = float(grid[int(np.argmax([f1_score(yv, pv >= t) for t in grid]))])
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


# ----------------------------------------------------------------------
# DCNv2-MoE + PLR + SwiGLU Deep Tower (Wang et al., WWW 2021)
# ----------------------------------------------------------------------
class MoECrossLayer(nn.Module):
    def __init__(self, d: int, rank: int = 48, n_experts: int = 4):
        super().__init__()
        self.u = nn.Parameter(torch.randn(n_experts, d, rank) * (1.0 / math.sqrt(d)))
        self.v = nn.Parameter(torch.randn(n_experts, rank, d) * (1.0 / math.sqrt(rank)))
        self.b = nn.Parameter(torch.zeros(d))
        self.gate = nn.Linear(d, n_experts)
        self.norm = nn.LayerNorm(d)

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.gate(x), dim=-1)  # (B, E)
        # Batched low-rank expert transforms: (B, E, D)
        h = torch.einsum("bd,edr->ber", x, self.u)
        h = torch.tanh(h)
        out = torch.einsum("ber,erd->bed", h, self.v)
        mix = torch.einsum("be,bed->bd", w, out) + self.b
        return self.norm(x + x0 * mix)


class DCNv2MoEPLR(nn.Module):
    def __init__(self, n_num: int, cat_sizes: list[int], d_cross: int = 192, d_deep: int = 384, n_cross: int = 5, n_experts: int = 4, dropout: float = 0.12):
        super().__init__()
        self.plr = PeriodicEmbeddings(n_num, n_freqs=4, sigma=0.15)
        self.embs = nn.ModuleList([nn.Embedding(sz + 2, min(24, max(6, (sz + 1) // 6))) for sz in cat_sizes])
        in_dim = n_num + n_num * 8 + sum(e.embedding_dim for e in self.embs)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_cross), nn.LayerNorm(d_cross), nn.SiLU())
        self.cross = nn.ModuleList([MoECrossLayer(d_cross, rank=48, n_experts=n_experts) for _ in range(n_cross)])
        self.deep_in = nn.Sequential(nn.Linear(in_dim, d_deep), nn.LayerNorm(d_deep), nn.SiLU())
        self.deep_blocks = nn.ModuleList([SwiGLUResBlock(d_deep, d_deep * 2, dropout) for _ in range(3)])
        self.norm_d = nn.LayerNorm(d_deep)
        self.head15 = nn.Linear(d_cross + d_deep, 1)
        self.head60 = nn.Linear(d_cross + d_deep, 1)
        self.head_reg = nn.Linear(d_cross + d_deep, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor):
        embs = [e(x_cat[:, i]) for i, e in enumerate(self.embs)]
        raw = torch.cat([x_num, self.plr(x_num), *embs], dim=1)
        x0 = self.in_proj(raw)
        xc = x0
        for layer in self.cross:
            xc = layer(x0, xc)
        xd = self.deep_in(raw)
        for blk in self.deep_blocks:
            xd = blk(xd)
        h = torch.cat([xc, self.norm_d(xd)], dim=1)
        return self.head15(h).squeeze(-1), self.head60(h).squeeze(-1), self.head_reg(h).squeeze(-1)


def main(stages: list[str]) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[GPU ZOO] Device={DEVICE} | stages={stages}", flush=True)
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    oof = dict(np.load(OOF)) if OOF.exists() else {}

    va = pd.read_parquet(PROCESSED_DIR / "val_matrix.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "test_matrix.parquet")
    yv = va.y_del15.to_numpy(np.int32)
    yt = te.y_del15.to_numpy(np.int32)
    landed = te.prior_leg_available.to_numpy() > 0.5
    pf = pq.ParquetFile(FULL)
    n_rows = pf.metadata.num_rows
    n_rg = pf.num_row_groups
    res["data"] = {
        "train_rows": n_rows, "val_rows": len(va), "test_rows": len(te),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }

    def save() -> None:
        OUT.write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
        np.savez_compressed(OOF, **oof)

    def record(key: str, pv: np.ndarray, pt: np.ndarray, **extra) -> None:
        res[key] = {**score_all(yt, pt, landed, yv, pv), **extra}
        oof[f"val_{key}"] = pv.astype(np.float32)
        oof[f"test_{key}"] = pt.astype(np.float32)
        save()
        print(f"  [{key}] AUC={res[key]['roc_auc']:.5f} PR={res[key]['pr_auc']:.5f} ECE={res[key]['ece']:.5f} landed_AUC={res[key]['roc_auc_inbound_landed']:.5f}", flush=True)

    mu_t = torch.tensor(MU, device=DEVICE)
    sd_t = torch.tensor(SD, device=DEVICE)
    cat_sizes = [len(CATS[c]) for c in CAT]

    def prep_tensors(df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        xn = torch.from_numpy(encode_cols(df, NUM)).to(DEVICE)
        xn = ((xn - mu_t) / sd_t).clamp(-6.0, 6.0)
        xc = torch.from_numpy(encode_cols(df, CAT).astype(np.int64)).to(DEVICE) + 1
        return xn, xc

    def stream_train_nn(name: str, net: nn.Module, epochs: int, bs: int, lr: float, kind: str, multi_task: bool = False):
        t0 = time.time()
        n_params = sum(p.numel() for p in net.parameters())
        print(f"[{name}] params={n_params:,} | rows={n_rows:,} | epochs={epochs} | bs={bs}", flush=True)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
        total_steps = epochs * (n_rows // bs + n_rg // 4 + 10)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.08)
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
        rng = np.random.default_rng(SEED)
        groups = np.arange(n_rg)

        def infer_df(df: pd.DataFrame, step: int = 32_768) -> np.ndarray:
            net.eval()
            out = []
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                for i in range(0, len(df), step):
                    xn, xc = prep_tensors(df.iloc[i:i + step])
                    if kind == "tabm":
                        logits = net(xn).squeeze(-1)  # (B, k)
                        probs = torch.sigmoid(logits).mean(dim=1)
                    elif kind == "ft":
                        probs = torch.sigmoid(net(xn, xc)[0])
                    else:
                        probs = torch.sigmoid(net(xn, xc)[0])
                    out.append(probs.float().cpu().numpy())
            return np.concatenate(out)

        best_auc, keep = -1.0, None
        for ep in range(1, epochs + 1):
            net.train()
            rng.shuffle(groups)
            cols_need = list(dict.fromkeys([*NUM, *CAT, "y_del15"] + (["y_del60", "y_arr_delay_min"] if multi_task else [])))
            for g in range(0, len(groups), 3):
                df = pf.read_row_groups(groups[g:g + 3].tolist(), columns=cols_need).to_pandas()
                xn, xc = prep_tensors(df)
                y15 = torch.from_numpy(df.y_del15.to_numpy(np.float32)).to(DEVICE)
                if multi_task:
                    y60 = torch.from_numpy(df.y_del60.to_numpy(np.float32)).to(DEVICE)
                    yr = torch.from_numpy(df.y_arr_delay_min.to_numpy(np.float32)).to(DEVICE) / 60.0
                perm = torch.randperm(len(df), device=DEVICE)
                for i in range(0, len(df) - 256, bs):
                    b = perm[i:i + bs]
                    with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                        if kind == "tabm":
                            logits = net(xn[b]).squeeze(-1)
                            loss = F.binary_cross_entropy_with_logits(logits, y15[b].unsqueeze(1).expand(-1, logits.shape[1]))
                        elif multi_task and kind == "dcn":
                            a, c60, r = net(xn[b], xc[b])
                            loss = F.binary_cross_entropy_with_logits(a, y15[b]) + 0.3 * F.binary_cross_entropy_with_logits(c60, y60[b]) + 0.12 * F.smooth_l1_loss(r, yr[b])
                        else:
                            a, r = net(xn[b], xc[b])
                            loss = F.binary_cross_entropy_with_logits(a, y15[b]) + 0.12 * F.smooth_l1_loss(r, yr[b])
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    if sched.last_epoch < sched.total_steps - 1:
                        sched.step()
                del df, xn, xc, y15
                gc.collect()
            pv = infer_df(va)
            vauc = roc_auc_score(yv, pv)
            print(f"  {name} ep {ep}/{epochs} val_AUC={vauc:.5f} ({time.time() - t0:.0f}s)", flush=True)
            if vauc > best_auc:
                best_auc = vauc
                keep = {kk: vv.cpu().clone() for kk, vv in net.state_dict().items()}
        net.load_state_dict(keep)
        pv, pt = infer_df(va), infer_df(te)
        torch.save(keep, MODELS_DIR / f"{name}.pt")
        dt = round(time.time() - t0, 1)
        del opt, sched, scaler, keep
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        return pv, pt, n_params, dt

    # 1. XGBoost CUDA Lossguide (leaf-wise)
    if "xgb_lossguide" in stages:
        t0 = time.time()
        print("[xgb_lossguide_full] Streaming 12M rows to CUDA (lossguide, max_leaves=511, max_bin=512)...", flush=True)
        dtr = xgb.QuantileDMatrix(ParquetIter(ALL), max_bin=512)
        dva = xgb.QuantileDMatrix(encode_cols(va, ALL), label=va.y_del15.to_numpy(np.float32), feature_names=ALL, ref=dtr, max_bin=512)
        params = {
            "tree_method": "hist", "device": "cuda", "grow_policy": "lossguide",
            "max_leaves": 511, "max_depth": 0, "min_child_weight": 220,
            "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.55,
            "reg_alpha": 1.5, "reg_lambda": 10.0, "objective": "binary:logistic",
            "eval_metric": "auc", "max_bin": 512, "seed": SEED + 7,
        }
        m = xgb.train(params, dtr, num_boost_round=3000, evals=[(dva, "val")], early_stopping_rounds=80, verbose_eval=250)
        m = m[: m.best_iteration + 1]
        m.save_model(str(MODELS_DIR / "xgboost_lossguide_full.ubj"))
        pv = m.predict(xgb.DMatrix(encode_cols(va, ALL), feature_names=ALL))
        pt = m.predict(xgb.DMatrix(encode_cols(te, ALL), feature_names=ALL))
        record("xgb_lossguide_full", pv, pt, train_rows=n_rows, rounds=m.num_boosted_rounds(), train_sec=round(time.time() - t0, 1), family="GBDT GPU (Lossguide 12M)")
        del dtr, dva, m
        gc.collect()

    # 2. CatBoost GPU Oblivious Trees (5M hash sample -> fits cleanly in 6GB VRAM!)
    if "catboost_full" in stages:
        from catboost import CatBoostClassifier, Pool
        t0 = time.time()
        cb_rows = 4_800_000
        print(f"[catboost_full] Sampling {cb_rows:,} rows (oblivious depth=8, CUDA)...", flush=True)
        chunks, yc = [], []
        n_per_rg = max(1, cb_rows // n_rg)
        rng = np.random.default_rng(SEED)
        for i in range(n_rg):
            tbl = pf.read_row_group(i, columns=[*ALL, "y_del15"]).to_pandas()
            if len(tbl) > n_per_rg:
                tbl = tbl.sample(n_per_rg, random_state=int(rng.integers(1e9)))
            chunks.append(encode_cols(tbl, ALL))
            yc.append(tbl.y_del15.to_numpy(np.int32))
            del tbl
        Xtr = np.concatenate(chunks, axis=0)[:cb_rows]
        ytr = np.concatenate(yc, axis=0)[:cb_rows]
        del chunks, yc
        gc.collect()
        Xva = encode_cols(va, ALL)
        Xte = encode_cols(te, ALL)
        cb = CatBoostClassifier(
            iterations=4000, learning_rate=0.055, depth=8, l2_leaf_reg=8.0,
            eval_metric="AUC", loss_function="Logloss", task_type="GPU",
            early_stopping_rounds=150, random_seed=SEED, verbose=500,
            gpu_ram_part=0.80,
        )
        cb.fit(Pool(Xtr, ytr), eval_set=Pool(Xva, yv), use_best_model=True)
        cb.save_model(str(MODELS_DIR / "catboost_full.cbm"))
        pv = cb.predict_proba(Xva)[:, 1]
        pt = cb.predict_proba(Xte)[:, 1]
        record("catboost_full", pv, pt, train_rows=int(len(Xtr)), best_iter=int(cb.get_best_iteration()), train_sec=round(time.time() - t0, 1), family="GBDT GPU (CatBoost Oblivious 4.8M)")
        del Xtr, ytr, Xva, Xte, cb
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # 3. DCNv2-MoE + PLR + SwiGLU Deep (12M streamed, CUDA AMP)
    if "dcnv2_moe_full" in stages:
        net = DCNv2MoEPLR(len(NUM), cat_sizes, d_cross=192, d_deep=384, n_cross=5, n_experts=4, dropout=0.10).to(DEVICE)
        pv, pt, n_p, dt = stream_train_nn("dcnv2_moe_full", net, epochs=3, bs=4096, lr=1.4e-3, kind="dcn", multi_task=True)
        record("dcnv2_moe_full", pv, pt, train_rows=n_rows, num_params=n_p, train_sec=dt, family="Deep Learning (DCNv2-MoE PLR 12M)")
        del net

    # 4. TabM ICLR 2025 k=32 BatchEnsemble (12M streamed, CUDA AMP)
    if "tabm_full" in stages:
        import tabm
        from rtdl_num_embeddings import LinearReLUEmbeddings
        k = 32
        net = tabm.TabM.make(
            n_num_features=len(NUM), k=k, d_out=1,
            num_embeddings=LinearReLUEmbeddings(len(NUM), 10),
            d_block=512, n_blocks=3, dropout=0.10,
        ).to(DEVICE)
        pv, pt, n_p, dt = stream_train_nn("tabm_full", net, epochs=3, bs=2048, lr=1.6e-3, kind="tabm", multi_task=False)
        record("tabm_full", pv, pt, train_rows=n_rows, num_params=n_p, k=k, train_sec=dt, family="Deep Learning (TabM ICLR25 k=32 12M)")
        del net

    # 5. FT-Transformer Full (12M streamed, d_token=128, 8 heads, 4 layers, CUDA AMP)
    if "ft_full" in stages:
        groups = build_semantic_groups(NUM)
        net = FTTransformer(len(NUM), cat_sizes, groups, d_token=128, n_heads=8, n_layers=4, dropout=0.10).to(DEVICE)
        pv, pt, n_p, dt = stream_train_nn("ft_transformer_full", net, epochs=2, bs=2048, lr=1.0e-3, kind="ft", multi_task=True)
        # Export learned self-attention weights from first 4k test rows
        net.eval()
        token_names = ["[CLS]"] + [g[0] for g in groups] + CAT
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            xn, xc = prep_tensors(te.iloc[:4096])
            _, _, attn = net(xn, xc, return_attn=True)
            attn_mean = attn.mean(dim=0).float().cpu().numpy()
        (ARTIFACTS_DIR / "ft_full_attention.json").write_text(json.dumps({
            "tokens": token_names, "cls_to_token": {t: round(float(v), 5) for t, v in zip(token_names, attn_mean[0])},
            "matrix": [[round(float(x), 4) for x in row] for row in attn_mean],
        }, indent=2), encoding="utf-8", newline="\n")
        record("ft_transformer_full", pv, pt, train_rows=n_rows, num_params=n_p, train_sec=dt, family="Deep Learning (FT-Transformer 12M)")
        del net

    # 6. Upgrade live serving model check (SERVE_FEATURES ONLY, 12M rows!)
    if "serve_upgrade" in stages:
        cols = SERVE_FEATURES
        t0 = time.time()
        print("[serve_xgb_deep] Training depth=10 SERVE_FEATURES-only XGBoost on 12M rows...", flush=True)
        dtr = xgb.QuantileDMatrix(ParquetIter(cols), max_bin=384)
        dva = xgb.QuantileDMatrix(encode_cols(va, cols), label=va.y_del15.to_numpy(np.float32), feature_names=cols, ref=dtr, max_bin=384)
        m = xgb.train({
            "tree_method": "hist", "device": "cuda", "objective": "binary:logistic", "eval_metric": "auc",
            "max_depth": 10, "min_child_weight": 260, "learning_rate": 0.03,
            "max_bin": 384, "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.5, "reg_lambda": 10.0, "seed": SEED,
        }, dtr, num_boost_round=2500, evals=[(dva, "val")], early_stopping_rounds=80, verbose_eval=250)
        m = m[: m.best_iteration + 1]
        m.save_model(str(MODELS_DIR / "serve_xgb_deep.ubj"))
        pv = m.predict(xgb.DMatrix(encode_cols(va, cols), feature_names=cols))
        pt = m.predict(xgb.DMatrix(encode_cols(te, cols), feature_names=cols))
        # Platt calibration on val
        L = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        cal = LogisticRegression(C=1e3).fit(L(pv)[:, None], yv)
        pvc = cal.predict_proba(L(pv)[:, None])[:, 1]
        ptc = cal.predict_proba(L(pt)[:, None])[:, 1]
        record("serve_xgb_deep", pvc, ptc, train_rows=n_rows, rounds=m.num_boosted_rounds(),
               calibration={"slope": round(float(cal.coef_[0, 0]), 4), "bias": round(float(cal.intercept_[0]), 4)},
               train_sec=round(time.time() - t0, 1), family="Live Serving (XGBoost depth=10 12M)")
        del dtr, dva, m
        gc.collect()

    # 7. Grand Stack v5 across ALL 12M + prior zoo models
    if "stack" in stages:
        L = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        pool = {}
        for fn in ("oof_tabular_preds.npz", "oof_dl_preds.npz", "oof_nextgen_dl_preds.npz", "oof_fullscale_preds.npz", "oof_gpu_zoo.npz"):
            fp = PROCESSED_DIR / fn
            if not fp.exists():
                continue
            z = np.load(fp)
            for k in z.files:
                if z[k].ndim == 1 and len(z[k]) in (len(yv), len(yt)):
                    if k.startswith(("val_", "test_")) and "serve" not in k and "t2h" not in k and "logreg" not in k and "no_stgnn" not in k and "60" not in k and "reg" not in k and "stack" not in k and "prev_" not in k:
                        pool[k] = z[k]
        names = sorted({k[4:] for k in pool if k.startswith("val_") and f"test_{k[4:]}" in pool and len(pool[k]) == len(yv) and len(pool[f"test_{k[4:]}"]) == len(yt)})
        print(f"[stack_v5] Blending {len(names)} candidate models: {names}", flush=True)
        V = np.stack([L(pool[f"val_{n}"]) for n in names], axis=1)
        T = np.stack([L(pool[f"test_{n}"]) for n in names], axis=1)

        def nll(w):
            z = V @ w[:-1] + w[-1]
            p = 1 / (1 + np.exp(-z))
            g = p - yv
            return float(np.mean(np.logaddexp(0, z) - yv * z)), np.r_[V.T @ g, g.sum()] / len(yv)

        w = minimize(nll, np.r_[np.full(len(names), 1.0 / len(names)), 0.0], jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(names) + [(None, None)]).x
        sig = lambda z: 1 / (1 + np.exp(-z))
        record(
            "stack_v5", sig(V @ w[:-1] + w[-1]), sig(T @ w[:-1] + w[-1]),
            weights={n: round(float(x), 4) for n, x in zip(names, w[:-1])},
            bias=round(float(w[-1]), 4),
            n_candidates=len(names),
            n_active=int(sum(x > 0.005 for x in w[:-1])),
            family="Meta-Ensemble (Full-Scale 12M GPU Zoo)",
        )
        # Mirror to frontend/public/data/ for EvidenceView
        shutil.copyfile(OUT, FRONTEND_DATA_DIR / "gpu_zoo_metrics.json")
        print(f"SAVED {OUT} & mirrored to frontend/public/data/gpu_zoo_metrics.json", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["xgb_lossguide", "catboost_full", "dcnv2_moe_full", "tabm_full", "ft_full", "serve_upgrade", "stack"])

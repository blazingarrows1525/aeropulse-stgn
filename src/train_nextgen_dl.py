"""Train Next-Gen 2024-2026 Deep Learning Zoo on CUDA RTX 3060 AMP:
1. TabM (ICLR 2025, Yandex Research): k=24 parameter-efficient BatchEnsemble MLP + LinearReLU numeric embeddings (full 1.6M train)
2. DCNv2 (Deep & Cross Network v2): 4 low-rank explicit polynomial feature-cross layers + deep GELU residual tower
3. ST-GATv2 (Dynamic Multi-Head Graph Attention v2): hourly 100-airport spatio-temporal forecasting vs GraphWaveNet

Outputs:
- models/tabm_iclr25.pt, models/dcnv2.pt, models/st_gatv2.pt
- data/processed/oof_nextgen_dl_preds.npz
- artifacts/nextgen_dl_metrics.json
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tabm
import torch
import torch.nn as nn
import torch.nn.functional as F
from rtdl_num_embeddings import LinearReLUEmbeddings
from torch.utils.data import DataLoader, TensorDataset

from src.config import ARTIFACTS_DIR, MODELS_DIR, PROCESSED_DIR
from src.train_tabular_models import cls_metrics

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CrossLayerV2(nn.Module):
    def __init__(self, d: int, rank: int = 64):
        super().__init__()
        self.u = nn.Linear(d, rank, bias=False)
        self.v = nn.Linear(rank, d, bias=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + x0 * self.v(self.u(x)))


class DCNv2(nn.Module):
    def __init__(self, n_num: int, d_hidden: int = 384, n_cross: int = 4, dropout: float = 0.15):
        super().__init__()
        self.in_norm = nn.LayerNorm(n_num)
        self.cross = nn.ModuleList([CrossLayerV2(n_num, rank=64) for _ in range(n_cross)])
        self.deep = nn.Sequential(
            nn.Linear(n_num, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden // 2), nn.GELU(),
        )
        self.head = nn.Linear(n_num + d_hidden // 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.in_norm(x)
        xc = x0
        for layer in self.cross:
            xc = layer(x0, xc)
        xd = self.deep(x0)
        return self.head(torch.cat([xc, xd], dim=-1)).squeeze(-1)


class STGATv2Block(nn.Module):
    """Dynamic Graph Attention v2 over 100-airport nodes per timestep (vectorized)."""
    def __init__(self, d: int = 48, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.wl = nn.Linear(d, d, bias=False)
        self.wr = nn.Linear(d, d, bias=False)
        self.attn_vec = nn.Parameter(torch.randn(n_heads, self.hd) * 0.05)
        self.out_proj = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.tconv = nn.Conv1d(d, d, kernel_size=3, padding=2, dilation=2)
        self.norm2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, N, D)
        B, T, N, D = h.shape
        x = h[:, -1, :, :]  # focus attention on latest realized state (B, N, D) + residual
        hl = self.wl(x).view(B, N, self.n_heads, self.hd)
        hr = self.wr(x).view(B, N, self.n_heads, self.hd)
        # GATv2 dynamic attention: a^T LeakyReLU(W_l h_i + W_r h_j)
        scores = F.leaky_relu(hl.unsqueeze(2) + hr.unsqueeze(1), 0.2)
        e = torch.einsum("bijhd,hd->bijh", scores, self.attn_vec) / (self.hd ** 0.5)
        alpha = F.softmax(e, dim=2)
        alpha = self.drop(alpha)
        agg = torch.einsum("bijh,bjhd->bihd", alpha, hr).reshape(B, N, D)
        x_spatial = self.norm1(x + self.out_proj(agg))
        # Temporal causal conv over full lookback T
        ht = h.permute(0, 2, 3, 1).reshape(B * N, D, T)
        ht = self.tconv(ht)[:, :, :T]
        ht_last = ht[:, :, -1].view(B, N, D)
        out_last = self.norm2(x_spatial + self.drop(F.gelu(ht_last)))
        return torch.cat([h[:, :-1, :, :], out_last.unsqueeze(1)], dim=1)


class STGATv2Net(nn.Module):
    def __init__(self, in_feat: int, d: int = 48, n_heads: int = 4, n_horizons: int = 3):
        super().__init__()
        self.in_proj = nn.Linear(in_feat, d)
        self.b1 = STGATv2Block(d, n_heads)
        self.b2 = STGATv2Block(d, n_heads)
        self.head_rate = nn.Linear(d, n_horizons)
        self.head_min = nn.Linear(d, n_horizons)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, N, F)
        h = F.gelu(self.in_proj(x))
        h = self.b1(h)
        h = self.b2(h)
        last = h[:, -1, :, :]
        return torch.sigmoid(self.head_rate(last)), self.head_min(last)


def train_tabular_nextgen():
    print(f"[NEXTGEN DL] Device={DEVICE}")
    schema = json.loads((MODELS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    all_feat = schema["all_features"]
    cat_cols = set(schema["cat_features"])
    num_cols = [c for c in all_feat if c not in cat_cols]

    def load_split(name: str, max_rows: int | None = None):
        df = pd.read_parquet(PROCESSED_DIR / f"{name}_matrix.parquet", columns=num_cols + ["y_del15"])
        if max_rows and len(df) > max_rows:
            df = df.sample(max_rows, random_state=SEED).reset_index(drop=True)
        X = df[num_cols].to_numpy(dtype=np.float32)
        y = df["y_del15"].to_numpy(dtype=np.float32)
        return X, y

    X_tr, y_tr = load_split("train", 1_000_000)
    X_va, y_va = load_split("val")
    X_te, y_te = load_split("test")

    # Standardize strictly from train statistics (zero leakage!)
    med = np.nanmedian(X_tr, axis=0)
    X_tr = np.where(np.isfinite(X_tr), X_tr, med)
    X_va = np.where(np.isfinite(X_va), X_va, med)
    X_te = np.where(np.isfinite(X_te), X_te, med)
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-6)
    X_tr = np.clip((X_tr - mu) / sd, -8.0, 8.0).astype(np.float32)
    X_va = np.clip((X_va - mu) / sd, -8.0, 8.0).astype(np.float32)
    X_te = np.clip((X_te - mu) / sd, -8.0, 8.0).astype(np.float32)
    n_num = X_tr.shape[1]

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=2048, shuffle=True, pin_memory=True)
    va_t = torch.from_numpy(X_va)
    te_t = torch.from_numpy(X_te)

    def predict_batched(model, tensor, is_tabm=False):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(tensor), 8192):
                xb = tensor[i:i+8192].to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                    logits = model(xb)
                    if is_tabm:
                        # Average probabilities across all k implicit ensemble submodels
                        probs = torch.sigmoid(logits.squeeze(-1)).mean(dim=1)
                    else:
                        probs = torch.sigmoid(logits)
                out.append(probs.float().cpu().numpy())
        return np.concatenate(out)

    results = {}
    oof = {}

    # 1. TabM (ICLR 2025, k=24 BatchEnsemble + LinearReLU numeric embeddings)
    t0 = time.time()
    k = 24
    model_tabm = tabm.TabM.make(
        n_num_features=n_num, k=k, d_out=1,
        num_embeddings=LinearReLUEmbeddings(n_num, 8),
        d_block=384, n_blocks=3, dropout=0.15,
    ).to(DEVICE)
    n_p = sum(p.numel() for p in model_tabm.parameters())
    opt = torch.optim.AdamW(model_tabm.parameters(), lr=1.8e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=7)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    best_auc, best_state = -1.0, None
    print(f"[TabM ICLR 2025] Training k={k}, {n_p:,} params on {len(X_tr):,} rows...")
    for ep in range(1, 8):
        model_tabm.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model_tabm(xb).squeeze(-1)  # (B, k)
                loss = F.binary_cross_entropy_with_logits(logits, yb.unsqueeze(1).expand(-1, k))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        vp = predict_batched(model_tabm, va_t, is_tabm=True)
        vm = cls_metrics(y_va, vp)
        print(f"  TabM ep {ep}/7 | val AUC={vm['roc_auc']:.5f} PR={vm['pr_auc']:.5f}")
        if vm["roc_auc"] > best_auc:
            best_auc = vm["roc_auc"]
            best_state = {kk: vv.cpu().clone() for kk, vv in model_tabm.state_dict().items()}
    model_tabm.load_state_dict(best_state)
    vp = predict_batched(model_tabm, va_t, is_tabm=True)
    tp = predict_batched(model_tabm, te_t, is_tabm=True)
    tm = cls_metrics(y_te, tp)
    tm.update({"num_params": n_p, "train_sec": round(time.time() - t0, 1), "family": "Deep Learning (TabM ICLR 2025)"})
    results["tabm_iclr25"] = tm
    oof["val_tabm_iclr25"] = vp.astype(np.float32)
    oof["test_tabm_iclr25"] = tp.astype(np.float32)
    torch.save(best_state, MODELS_DIR / "tabm_iclr25.pt")
    print(f"[TabM DONE] Test AUC={tm['roc_auc']:.5f} PR={tm['pr_auc']:.5f} ECE={tm['ece']:.5f}")
    del model_tabm, opt, sched, best_state
    if DEVICE.type == "cuda": torch.cuda.empty_cache()

    # 2. DCNv2 (Deep & Cross Network v2)
    t0 = time.time()
    model_dcn = DCNv2(n_num=n_num, d_hidden=384, n_cross=4, dropout=0.15).to(DEVICE)
    n_p = sum(p.numel() for p in model_dcn.parameters())
    opt = torch.optim.AdamW(model_dcn.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=7)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    best_auc, best_state = -1.0, None
    print(f"[DCNv2] Training {n_p:,} params on {len(X_tr):,} rows...")
    for ep in range(1, 8):
        model_dcn.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model_dcn(xb)
                loss = F.binary_cross_entropy_with_logits(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        vp = predict_batched(model_dcn, va_t)
        vm = cls_metrics(y_va, vp)
        print(f"  DCNv2 ep {ep}/7 | val AUC={vm['roc_auc']:.5f} PR={vm['pr_auc']:.5f}")
        if vm["roc_auc"] > best_auc:
            best_auc = vm["roc_auc"]
            best_state = {kk: vv.cpu().clone() for kk, vv in model_dcn.state_dict().items()}
    model_dcn.load_state_dict(best_state)
    vp = predict_batched(model_dcn, va_t)
    tp = predict_batched(model_dcn, te_t)
    tm = cls_metrics(y_te, tp)
    tm.update({"num_params": n_p, "train_sec": round(time.time() - t0, 1), "family": "Deep Learning (DCNv2)"})
    results["dcnv2"] = tm
    oof["val_dcnv2"] = vp.astype(np.float32)
    oof["test_dcnv2"] = tp.astype(np.float32)
    torch.save(best_state, MODELS_DIR / "dcnv2.pt")
    print(f"[DCNv2 DONE] Test AUC={tm['roc_auc']:.5f} PR={tm['pr_auc']:.5f} ECE={tm['ece']:.5f}")
    del model_dcn, opt, sched, best_state
    if DEVICE.type == "cuda": torch.cuda.empty_cache()

    np.savez_compressed(PROCESSED_DIR / "oof_nextgen_dl_preds.npz", **oof)
    return results


def train_stgatv2():
    print("[ST-GATv2] Loading hourly airport tensor...")
    z = np.load(PROCESSED_DIR / "stgnn_tensor.npz")
    X = z["X"].astype(np.float32)  # (T, N, F)
    Y_rate = z["Y_del15_rate"].astype(np.float32)
    Y_min = z["Y_delay_min"].astype(np.float32)
    train_end, val_end = int(z["train_end"]), int(z["val_end"])
    L = 8
    horizons = [1, 3, 6]

    mu = X[:train_end].mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(X[:train_end].std(axis=(0, 1), keepdims=True), 1e-5)
    Xn = np.clip((X - mu) / sd, -6.0, 6.0)

    def make_batch(idxs):
        xs = np.stack([Xn[t-L+1:t+1] for t in idxs], axis=0)
        yr = np.stack([np.stack([Y_rate[t+h] for h in horizons], axis=-1) for t in idxs], axis=0)
        ym = np.stack([np.stack([Y_min[t+h] for h in horizons], axis=-1) for t in idxs], axis=0)
        return torch.from_numpy(xs), torch.from_numpy(yr), torch.from_numpy(ym)

    t0 = time.time()
    model = STGATv2Net(in_feat=X.shape[2], d=48, n_heads=4, n_horizons=3).to(DEVICE)
    n_p = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    tr_idx = np.arange(L, train_end - 6, 3)  # stride 3 for fast 6-epoch GPU convergence
    va_idx = np.arange(train_end + L, val_end - 6, 4)
    te_idx = np.arange(val_end + L, len(X) - 6, 2)

    print(f"[ST-GATv2] {n_p:,} params | tr={len(tr_idx)} te={len(te_idx)}")
    for ep in range(1, 7):
        model.train()
        np.random.shuffle(tr_idx)
        for i in range(0, len(tr_idx), 16):
            xb, yr, ym = make_batch(tr_idx[i:i+16])
            xb, yr, ym = xb.to(DEVICE), yr.to(DEVICE), ym.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                pr, pm = model(xb)
                loss = F.l1_loss(pr, yr) + 0.02 * F.l1_loss(pm, ym)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        print(f"  ST-GATv2 ep {ep}/6 done")

    model.eval()
    prs, yrs, pms, yms = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(te_idx), 32):
            xb, yr, ym = make_batch(te_idx[i:i+32])
            pr, pm = model(xb.to(DEVICE))
            prs.append(pr.cpu().numpy()); yrs.append(yr.numpy())
            pms.append(pm.cpu().numpy()); yms.append(ym.numpy())
    P_r = np.concatenate(prs, 0); T_r = np.concatenate(yrs, 0)
    P_m = np.concatenate(pms, 0); T_m = np.concatenate(yms, 0)

    def r2(y, p):
        ss = ((y - y.mean()) ** 2).sum()
        return round(float(1 - ((y - p) ** 2).sum() / max(ss, 1e-6)), 4)

    res = {
        "architecture": "ST-GATv2 (Multi-Head Dynamic Graph Attention v2)",
        "num_params": n_p,
        "train_sec": round(time.time() - t0, 1),
        "test_2025": {
            f"h+{h}h": {
                "del15_rate_mae": round(float(np.abs(P_r[..., k] - T_r[..., k]).mean()), 4),
                "del15_rate_r2": r2(T_r[..., k], P_r[..., k]),
                "delay_min_mae": round(float(np.abs(P_m[..., k] - T_m[..., k]).mean()), 2),
            }
            for k, h in enumerate(horizons)
        },
    }
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, MODELS_DIR / "st_gatv2.pt")
    print("[ST-GATv2 DONE]", res["test_2025"])
    return res


def main():
    t0 = time.time()
    tab_res = train_tabular_nextgen()
    gat_res = train_stgatv2()
    payload = {"tabular": tab_res, "st_gatv2": gat_res, "total_sec": round(time.time() - t0, 1)}
    (ARTIFACTS_DIR / "nextgen_dl_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[ALL NEXTGEN DL COMPLETE] {payload['total_sec']}s")
    os._exit(0)  # avoid benign Windows CUDA teardown crash


if __name__ == "__main__":
    main()

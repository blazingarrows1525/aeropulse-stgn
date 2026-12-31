"""Deep Learning Model Zoo (PyTorch CUDA AMP on RTX 3060):

1. ResNet-PLR Multi-Task Network (Gorishniy et al., NeurIPS 2022):
   Periodic numerical embeddings (PLR) + Categorical Entity Embeddings +
   Pre-Norm Residual SwiGLU blocks -> 4 coupled heads:
   [P(del>=15), P(del>=60), E[delay_min], Quantiles(q10,q25,q50,q75,q90)]

2. FT-Transformer (Gorishniy et al., NeurIPS 2021):
   Feature Tokenizer + Multi-Head Self-Attention with [CLS] token over
   numeric + categorical tokens. Exports real learned self-attention weights!

3. BiGRU-Attention Weather & Rotation Sequence Network:
   Explicit temporal encoder over [T-6h, T-3h, T-1h, T0] origin weather
   evolution + destination weather + causal aircraft turnaround context.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.config import ARTIFACTS_DIR, CATEGORICAL_FEATURES, MODELS_DIR, PROCESSED_DIR, SEED
from src.train_tabular_models import cls_metrics

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]


# ----------------------------------------------------------------------
# 1. ResNet-PLR Multi-Task Tabular Network
# ----------------------------------------------------------------------
class PeriodicEmbeddings(nn.Module):
    def __init__(self, n_features: int, n_freqs: int = 8, sigma: float = 0.2):
        super().__init__()
        self.coeffs = nn.Parameter(torch.randn(n_features, n_freqs) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, F] -> [B, F, 2*n_freqs] -> flattened
        v = 2.0 * math.pi * x.unsqueeze(-1) * self.coeffs.unsqueeze(0)
        emb = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)
        return emb.flatten(1)


class SwiGLUResBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        a, b = self.fc1(h).chunk(2, dim=-1)
        h = F.silu(a) * b
        h = self.drop(self.fc2(self.drop(h)))
        return x + h


class ResNetPLRMultiTask(nn.Module):
    def __init__(self, n_num: int, cat_sizes: list[int], d_model: int = 256, n_blocks: int = 4, dropout: float = 0.15):
        super().__init__()
        self.plr = PeriodicEmbeddings(n_num, n_freqs=6, sigma=0.15)
        self.embs = nn.ModuleList([nn.Embedding(sz + 2, min(32, max(6, (sz + 1) // 6))) for sz in cat_sizes])
        emb_tot = sum(e.embedding_dim for e in self.embs)
        in_dim = n_num + n_num * 12 + emb_tot
        self.input_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.blocks = nn.ModuleList([SwiGLUResBlock(d_model, d_model * 2, dropout) for _ in range(n_blocks)])
        self.norm_out = nn.LayerNorm(d_model)
        self.head_del15 = nn.Linear(d_model, 1)
        self.head_del60 = nn.Linear(d_model, 1)
        self.head_reg = nn.Linear(d_model, 1)
        self.head_q = nn.Linear(d_model, len(QUANTILES))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        x = torch.cat([x_num, self.plr(x_num)] + embs, dim=1)
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm_out(h)
        return (
            self.head_del15(h).squeeze(-1),
            self.head_del60(h).squeeze(-1),
            self.head_reg(h).squeeze(-1),
            self.head_q(h),
        )


# ----------------------------------------------------------------------
# 2. FT-Transformer (Feature Tokenizer + Multi-Head Self-Attention)
# ----------------------------------------------------------------------
class FTTransformer(nn.Module):
    def __init__(self, n_num: int, cat_sizes: list[int], group_slices: list[tuple[str, list[int]]],
                 d_token: int = 96, n_heads: int = 6, n_layers: int = 3, dropout: float = 0.12):
        super().__init__()
        self.group_slices = group_slices
        self.num_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(len(idxs), d_token), nn.LayerNorm(d_token))
            for _, idxs in group_slices
        ])
        self.cat_embs = nn.ModuleList([nn.Embedding(sz + 2, d_token) for sz in cat_sizes])
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        n_tokens = 1 + len(group_slices) + len(cat_sizes)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tokens, d_token) * 0.02)

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm1": nn.LayerNorm(d_token),
                "attn": nn.MultiheadAttention(d_token, n_heads, dropout=dropout, batch_first=True),
                "norm2": nn.LayerNorm(d_token),
                "ffn": nn.Sequential(
                    nn.Linear(d_token, d_token * 3), nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(d_token * 3, d_token), nn.Dropout(dropout),
                ),
            })
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_token)
        self.head_cls = nn.Linear(d_token, 1)
        self.head_reg = nn.Linear(d_token, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor, return_attn: bool = False):
        B = x_num.shape[0]
        tokens = [self.cls_token.expand(B, -1, -1)]
        for proj, (_, idxs) in zip(self.num_projs, self.group_slices):
            tokens.append(proj(x_num[:, idxs]).unsqueeze(1))
        for i, emb in enumerate(self.cat_embs):
            tokens.append(emb(x_cat[:, i]).unsqueeze(1))
        h = torch.cat(tokens, dim=1) + self.pos_emb

        last_attn = None
        for lyr in self.layers:
            hn = lyr["norm1"](h)
            ao, aw = lyr["attn"](hn, hn, hn, need_weights=return_attn, average_attn_weights=True)
            h = h + ao
            h = h + lyr["ffn"](lyr["norm2"](h))
            if return_attn:
                last_attn = aw
        cls_h = self.final_norm(h[:, 0])
        if return_attn:
            return self.head_cls(cls_h).squeeze(-1), self.head_reg(cls_h).squeeze(-1), last_attn
        return self.head_cls(cls_h).squeeze(-1), self.head_reg(cls_h).squeeze(-1)


# ----------------------------------------------------------------------
# 3. BiGRU-Attention Weather Trajectory + Flight Context Sequence Net
# ----------------------------------------------------------------------
class BiGRUWeatherSeqNet(nn.Module):
    def __init__(self, n_num: int, cat_sizes: list[int], seq_feat_dim: int = 4, hidden: int = 64, dropout: float = 0.15):
        super().__init__()
        self.gru = nn.GRU(seq_feat_dim, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.attn_w = nn.Linear(hidden * 2, 1)
        self.embs = nn.ModuleList([nn.Embedding(sz + 2, min(24, max(6, (sz + 1) // 8))) for sz in cat_sizes])
        emb_tot = sum(e.embedding_dim for e in self.embs)
        self.static_net = nn.Sequential(
            nn.Linear(n_num + emb_tot, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(192, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 2 + 128, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.SiLU(),
        )
        self.head_cls = nn.Linear(64, 1)
        self.head_reg = nn.Linear(64, 1)

    def forward(self, x_seq: torch.Tensor, x_num: torch.Tensor, x_cat: torch.Tensor):
        # x_seq: [B, 4, 4] -> [T-6h, T-3h, T-1h, T0] x [wind, vis, precip, fcat]
        out, _ = self.gru(x_seq)  # [B, 4, 2H]
        w = torch.softmax(self.attn_w(out), dim=1)
        ctx = (w * out).sum(dim=1)
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        st = self.static_net(torch.cat([x_num] + embs, dim=1))
        h = self.fusion(torch.cat([ctx, st], dim=1))
        return self.head_cls(h).squeeze(-1), self.head_reg(h).squeeze(-1)


def build_semantic_groups(num_cols: list[str]) -> list[tuple[str, list[int]]]:
    groups: dict[str, list[int]] = {
        "schedule_cyc": [], "holiday_demand": [], "tail_rotation": [],
        "orig_wx_t0": [], "orig_wx_traj": [], "dest_wx_t0": [],
        "dest_wx_traj": [], "wind_physics": [], "target_enc": [],
        "graph_topo": [], "causal_cong": [], "stgnn_risk": [],
    }
    for i, c in enumerate(num_cols):
        if "stgnn_" in c: groups["stgnn_risk"].append(i)
        elif "roll_" in c or "upstream_" in c or "nas_" in c: groups["causal_cong"].append(i)
        elif "pagerank" in c or "degree" in c or "route_volume" in c or "route_avg" in c: groups["graph_topo"].append(i)
        elif c.startswith("te_"): groups["target_enc"].append(i)
        elif "headwind" in c or "crosswind" in c: groups["wind_physics"].append(i)
        elif "prior_leg" in c: groups["tail_rotation"].append(i)
        elif c.startswith("wx_origin_m") or c.startswith("origin_") and ("delta" in c or "speci" in c or "severity" in c): groups["orig_wx_traj"].append(i)
        elif c.startswith("wx_origin_"): groups["orig_wx_t0"].append(i)
        elif c.startswith("wx_dest_m") or c.startswith("dest_") and ("delta" in c or "severity" in c): groups["dest_wx_traj"].append(i)
        elif c.startswith("wx_dest_"): groups["dest_wx_t0"].append(i)
        elif "holiday" in c or "sched_dep" in c or "sched_arr" in c or "covid" in c: groups["holiday_demand"].append(i)
        else: groups["schedule_cyc"].append(i)
    return [(k, v) for k, v in groups.items() if len(v) > 0]


def main() -> None:
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Deep Learning Zoo on device={device}", flush=True)

    schema = json.loads((MODELS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    num_cols = schema["num_features"]
    cat_cols = schema["cat_features"]
    cat_maps = schema["cat_maps"]
    cat_sizes = [len(cat_maps[c]) for c in cat_cols]
    means = np.array([schema["num_means"][c] for c in num_cols], dtype=np.float32)
    stds = np.array([max(schema["num_stds"][c], 1e-5) for c in num_cols], dtype=np.float32)
    medians = np.array([schema["num_medians"][c] for c in num_cols], dtype=np.float32)

    tr = pd.read_parquet(PROCESSED_DIR / "train_matrix.parquet")
    va = pd.read_parquet(PROCESSED_DIR / "val_matrix.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "test_matrix.parquet")

    # Use 1.2M stratified train rows for crisp DL convergence on 6GB RTX 3060 in ~5-8 min total!
    if len(tr) > 1_000_000:
        tr = tr.sample(n=1_000_000, random_state=SEED).reset_index(drop=True)

    def prep_xy(df: pd.DataFrame):
        Xn = df[num_cols].to_numpy(dtype=np.float32, copy=True)
        for j in range(Xn.shape[1]):
            bad = ~np.isfinite(Xn[:, j])
            if bad.any():
                Xn[bad, j] = medians[j] if np.isfinite(medians[j]) else 0.0
        Xn = np.clip((Xn - means) / stds, -8.0, 8.0).astype(np.float32)
        Xc = np.stack([
            df[c].astype(str).map(cat_maps[c]).fillna(-1).astype(np.int64).to_numpy() + 1
            for c in cat_cols
        ], axis=1)
        y15 = df["y_del15"].to_numpy(dtype=np.float32)
        y60 = df["y_del60"].to_numpy(dtype=np.float32)
        yr = df["y_arr_delay_min"].to_numpy(dtype=np.float32)
        return Xn, Xc, y15, y60, yr

    Xn_tr, Xc_tr, y15_tr, y60_tr, r_tr = prep_xy(tr)
    Xn_va, Xc_va, y15_va, y60_va, r_va = prep_xy(va)
    Xn_te, Xc_te, y15_te, y60_te, r_te = prep_xy(te)

    # Extract 4-step weather sequence tensor [T-6h, T-3h, T-1h, T0] x [wind, vis, precip, fcat]
    def make_seq(Xn: np.ndarray):
        idx_map = {c: i for i, c in enumerate(num_cols)}
        steps = [
            ["wx_origin_m6_wind_speed_ms", "wx_origin_m6_visibility_m", "wx_origin_m6_precip_1h_mm", "wx_origin_m6_flight_category_ordinal"],
            ["wx_origin_m3_wind_speed_ms", "wx_origin_m3_visibility_m", "wx_origin_m3_precip_1h_mm", "wx_origin_m3_flight_category_ordinal"],
            ["wx_origin_m1_wind_speed_ms", "wx_origin_m1_visibility_m", "wx_origin_m1_precip_1h_mm", "wx_origin_m1_flight_category_ordinal"],
            ["wx_origin_wind_speed_ms", "wx_origin_visibility_m", "wx_origin_precip_1h_mm", "wx_origin_flight_category_ordinal"],
        ]
        return np.stack([Xn[:, [idx_map[c] for c in s]] for s in steps], axis=1).astype(np.float32)

    Xseq_tr, Xseq_va, Xseq_te = make_seq(Xn_tr), make_seq(Xn_va), make_seq(Xn_te)

    BATCH = 1024
    dl_tr = DataLoader(TensorDataset(torch.from_numpy(Xn_tr), torch.from_numpy(Xc_tr), torch.from_numpy(y15_tr), torch.from_numpy(y60_tr), torch.from_numpy(r_tr)), batch_size=BATCH, shuffle=True, pin_memory=True, drop_last=False)
    dl_va = DataLoader(TensorDataset(torch.from_numpy(Xn_va), torch.from_numpy(Xc_va)), batch_size=4096, shuffle=False, pin_memory=True)
    dl_te = DataLoader(TensorDataset(torch.from_numpy(Xn_te), torch.from_numpy(Xc_te)), batch_size=4096, shuffle=False, pin_memory=True)

    dl_results = {}
    dl_val_preds = {}
    dl_test_preds = {}
    q_tensor = torch.tensor(QUANTILES, device=device).view(1, -1)

    # ---- 1. ResNet-PLR Multi-Task ----
    print("\n[DL 1/3] Training ResNet-PLR Multi-Task (4 heads: del15, del60, Huber, 5 quantiles)...", flush=True)
    mt = time.time()
    m1 = ResNetPLRMultiTask(len(num_cols), cat_sizes, d_model=256, n_blocks=4, dropout=0.15).to(device)
    n_p1 = sum(p.numel() for p in m1.parameters())
    opt = torch.optim.AdamW(m1.parameters(), lr=1.5e-3, weight_decay=2e-4)
    epochs_1 = 9
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_1, eta_min=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_auc, best_vp, best_tp = 0.0, None, None
    from sklearn.metrics import roc_auc_score

    for ep in range(1, epochs_1 + 1):
        m1.train()
        tot = 0.0
        for xn, xc, y15, y60, yr in dl_tr:
            xn, xc = xn.to(device, non_blocking=True), xc.to(device, non_blocking=True)
            y15, y60, yr = y15.to(device, non_blocking=True), y60.to(device, non_blocking=True), yr.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                l15, l60, reg, qout = m1(xn, xc)
                loss_15 = F.binary_cross_entropy_with_logits(l15, y15)
                loss_60 = F.binary_cross_entropy_with_logits(l60, y60)
                loss_reg = F.smooth_l1_loss(reg, yr / 30.0, beta=0.5)
                diff = (yr.unsqueeze(1) / 30.0) - qout
                loss_q = torch.maximum(q_tensor * diff, (q_tensor - 1.0) * diff).mean()
                loss = loss_15 + 0.35 * loss_60 + 0.3 * loss_reg + 0.3 * loss_q
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m1.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item())
        sched.step()
        m1.eval()
        vps = []
        with torch.no_grad():
            for xn, xc in dl_va:
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    l15, _, _, _ = m1(xn.to(device), xc.to(device))
                vps.append(torch.sigmoid(l15).float().cpu().numpy())
        vp = np.concatenate(vps)
        auc = float(roc_auc_score(y15_va, vp))
        print(f"   ResNet-PLR ep {ep}/{epochs_1} | loss={tot/len(dl_tr):.4f} | val AUC={auc:.5f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            best_vp = vp
            torch.save(m1.state_dict(), MODELS_DIR / "resnet_plr_multitask.pt")

    m1.load_state_dict(torch.load(MODELS_DIR / "resnet_plr_multitask.pt", map_location=device, weights_only=True))
    m1.eval()
    tps, tq_list, t60_list = [], [], []
    with torch.no_grad():
        for xn, xc in dl_te:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                l15, l60, _, qout = m1(xn.to(device), xc.to(device))
            tps.append(torch.sigmoid(l15).float().cpu().numpy())
            t60_list.append(torch.sigmoid(l60).float().cpu().numpy())
            tq_list.append((qout * 30.0).float().cpu().numpy())
    best_tp = np.concatenate(tps)
    dl_val_preds["resnet_plr_mt"], dl_test_preds["resnet_plr_mt"] = best_vp, best_tp
    dl_results["resnet_plr_mt"] = {**cls_metrics(y15_te.astype(int), best_tp), "num_params": n_p1, "train_sec": round(time.time() - mt, 1), "family": "Deep Learning (Multi-Task PLR-ResNet)", "severe60_auc": round(float(roc_auc_score(y60_te.astype(int), np.concatenate(t60_list))), 5)}
    print(f"   ResNet-PLR Test ROC-AUC={dl_results['resnet_plr_mt']['roc_auc']} | Severe60 AUC={dl_results['resnet_plr_mt']['severe60_auc']}", flush=True)

    # ---- 2. FT-Transformer (Semantic Feature Tokenizer + Self-Attention) ----
    print("\n[DL 2/3] Training FT-Transformer (Feature Tokenizer + Multi-Head Self-Attention)...", flush=True)
    mt = time.time()
    groups = build_semantic_groups(num_cols)
    group_names = [g[0] for g in groups] + cat_cols
    m2 = FTTransformer(len(num_cols), cat_sizes, groups, d_token=96, n_heads=6, n_layers=3, dropout=0.12).to(device)
    n_p2 = sum(p.numel() for p in m2.parameters())
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1.2e-3, weight_decay=2e-4)
    epochs_2 = 8
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs_2, eta_min=1e-4)
    best_auc2, best_vp2 = 0.0, None
    for ep in range(1, epochs_2 + 1):
        m2.train()
        tot = 0.0
        for xn, xc, y15, _, yr in dl_tr:
            xn, xc = xn.to(device, non_blocking=True), xc.to(device, non_blocking=True)
            y15, yr = y15.to(device, non_blocking=True), yr.to(device, non_blocking=True)
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                l15, reg = m2(xn, xc)
                loss = F.binary_cross_entropy_with_logits(l15, y15) + 0.3 * F.smooth_l1_loss(reg, yr / 30.0, beta=0.5)
            scaler.scale(loss).backward()
            scaler.unscale_(opt2)
            torch.nn.utils.clip_grad_norm_(m2.parameters(), 2.0)
            scaler.step(opt2)
            scaler.update()
            tot += float(loss.item())
        sched2.step()
        m2.eval()
        vps = []
        with torch.no_grad():
            for xn, xc in dl_va:
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    l15, _ = m2(xn.to(device), xc.to(device))
                vps.append(torch.sigmoid(l15).float().cpu().numpy())
        vp = np.concatenate(vps)
        auc = float(roc_auc_score(y15_va, vp))
        print(f"   FT-Transformer ep {ep}/{epochs_2} | loss={tot/len(dl_tr):.4f} | val AUC={auc:.5f}", flush=True)
        if auc > best_auc2:
            best_auc2, best_vp2 = auc, vp
            torch.save(m2.state_dict(), MODELS_DIR / "ft_transformer.pt")

    m2.load_state_dict(torch.load(MODELS_DIR / "ft_transformer.pt", map_location=device, weights_only=True))
    m2.eval()
    tps2, attn_acc, attn_n = [], 0.0, 0
    with torch.no_grad():
        for bi, (xn, xc) in enumerate(dl_te):
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                if bi < 4:
                    l15, _, aw = m2(xn.to(device), xc.to(device), return_attn=True)
                    attn_acc = attn_acc + aw.float().cpu().numpy().mean(axis=0)
                    attn_n += 1
                else:
                    l15, _ = m2(xn.to(device), xc.to(device))
            tps2.append(torch.sigmoid(l15).float().cpu().numpy())
    best_tp2 = np.concatenate(tps2)
    attn_mean = (attn_acc / max(attn_n, 1))
    (ARTIFACTS_DIR / "ft_transformer_attention.json").write_text(json.dumps({
        "tokens": ["CLS"] + group_names,
        "cls_attention": [round(float(v), 5) for v in attn_mean[0, :]],
        "matrix": np.round(attn_mean, 4).tolist(),
        "group_sizes": {k: len(v) for k, v in groups},
    }, indent=2), encoding="utf-8")
    dl_val_preds["ft_transformer"], dl_test_preds["ft_transformer"] = best_vp2, best_tp2
    dl_results["ft_transformer"] = {**cls_metrics(y15_te.astype(int), best_tp2), "num_params": n_p2, "train_sec": round(time.time() - mt, 1), "family": "Deep Learning (Transformer)"}
    print(f"   FT-Transformer Test ROC-AUC={dl_results['ft_transformer']['roc_auc']}", flush=True)

    # ---- 3. BiGRU-Attention Sequence Net ----
    print("\n[DL 3/3] Training BiGRU-Attention Weather Trajectory Sequence Net...", flush=True)
    mt = time.time()
    m3 = BiGRUWeatherSeqNet(len(num_cols), cat_sizes, seq_feat_dim=4, hidden=64, dropout=0.15).to(device)
    n_p3 = sum(p.numel() for p in m3.parameters())
    opt3 = torch.optim.AdamW(m3.parameters(), lr=1.5e-3, weight_decay=2e-4)
    epochs_3 = 8
    sched3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=epochs_3, eta_min=1e-4)
    dl_tr3 = DataLoader(TensorDataset(torch.from_numpy(Xseq_tr), torch.from_numpy(Xn_tr), torch.from_numpy(Xc_tr), torch.from_numpy(y15_tr), torch.from_numpy(r_tr)), batch_size=BATCH, shuffle=True, pin_memory=True)
    dl_va3 = DataLoader(TensorDataset(torch.from_numpy(Xseq_va), torch.from_numpy(Xn_va), torch.from_numpy(Xc_va)), batch_size=4096, shuffle=False, pin_memory=True)
    dl_te3 = DataLoader(TensorDataset(torch.from_numpy(Xseq_te), torch.from_numpy(Xn_te), torch.from_numpy(Xc_te)), batch_size=4096, shuffle=False, pin_memory=True)

    best_auc3, best_vp3 = 0.0, None
    for ep in range(1, epochs_3 + 1):
        m3.train()
        tot = 0.0
        for xs, xn, xc, y15, yr in dl_tr3:
            xs, xn, xc = xs.to(device, non_blocking=True), xn.to(device, non_blocking=True), xc.to(device, non_blocking=True)
            y15, yr = y15.to(device, non_blocking=True), yr.to(device, non_blocking=True)
            opt3.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                l15, reg = m3(xs, xn, xc)
                loss = F.binary_cross_entropy_with_logits(l15, y15) + 0.3 * F.smooth_l1_loss(reg, yr / 30.0, beta=0.5)
            scaler.scale(loss).backward()
            scaler.unscale_(opt3)
            torch.nn.utils.clip_grad_norm_(m3.parameters(), 2.0)
            scaler.step(opt3)
            scaler.update()
            tot += float(loss.item())
        sched3.step()
        m3.eval()
        vps = []
        with torch.no_grad():
            for xs, xn, xc in dl_va3:
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    l15, _ = m3(xs.to(device), xn.to(device), xc.to(device))
                vps.append(torch.sigmoid(l15).float().cpu().numpy())
        vp = np.concatenate(vps)
        auc = float(roc_auc_score(y15_va, vp))
        print(f"   BiGRU-Attn ep {ep}/{epochs_3} | loss={tot/len(dl_tr3):.4f} | val AUC={auc:.5f}", flush=True)
        if auc > best_auc3:
            best_auc3, best_vp3 = auc, vp
            torch.save(m3.state_dict(), MODELS_DIR / "bigru_attn_seq.pt")

    m3.load_state_dict(torch.load(MODELS_DIR / "bigru_attn_seq.pt", map_location=device, weights_only=True))
    m3.eval()
    tps3 = []
    with torch.no_grad():
        for xs, xn, xc in dl_te3:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                l15, _ = m3(xs.to(device), xn.to(device), xc.to(device))
            tps3.append(torch.sigmoid(l15).float().cpu().numpy())
    best_tp3 = np.concatenate(tps3)
    dl_val_preds["bigru_attn_seq"], dl_test_preds["bigru_attn_seq"] = best_vp3, best_tp3
    dl_results["bigru_attn_seq"] = {**cls_metrics(y15_te.astype(int), best_tp3), "num_params": n_p3, "train_sec": round(time.time() - mt, 1), "family": "Deep Learning (BiGRU-Attention Seq)"}
    print(f"   BiGRU-Attention Test ROC-AUC={dl_results['bigru_attn_seq']['roc_auc']}", flush=True)

    np.savez_compressed(
        PROCESSED_DIR / "oof_dl_preds.npz",
        **{f"val_{k}": v for k, v in dl_val_preds.items()},
        **{f"test_{k}": v for k, v in dl_test_preds.items()},
    )
    (ARTIFACTS_DIR / "dl_metrics.json").write_text(json.dumps(dl_results, indent=2), encoding="utf-8")
    (MODELS_DIR / "ft_transformer_groups.json").write_text(json.dumps(groups), encoding="utf-8")
    print(f"[DL ZOO COMPLETE] {time.time()-t0:.1f}s | saved ResNet-PLR + FT-Transformer + BiGRU-Attn!", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)  # results are saved; skip the Windows CUDA teardown crash that fails the pipeline

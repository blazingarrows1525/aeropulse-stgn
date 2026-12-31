"""End-to-end AeroPulse ST-GNN training & evaluation orchestrator."""
from __future__ import annotations

import subprocess
import sys
import time

STEPS = [
    ("Graph Topology & 100-Airport Hourly ST-GNN Tensor", "src.build_graph_and_tensor"),
    ("Graph WaveNet ST-GNN (PyTorch CUDA AMP) + Shockwave Tensors", "src.train_stgnn"),
    ("Out-of-Core DuckDB Feature Engineering + ST-GNN Fusion", "src.build_training_dataset"),
    ("GBDT GPU Suite (LightGBM, XGBoost, CatBoost, CQR, TreeSHAP)", "src.train_tabular_models"),
    ("Deep Learning Zoo (ResNet-PLR, FT-Transformer, BiGRU-Attn)", "src.train_deep_learning"),
    ("Meta-Stacking Ensemble, Calibration, Slices & Web Export", "src.evaluate_and_export"),
]

def main() -> None:
    t_all = time.time()
    for i, (label, mod) in enumerate(STEPS, 1):
        print(f"\n{'='*72}\nSTEP {i}/{len(STEPS)}: {label}\n{'='*72}", flush=True)
        t0 = time.time()
        rc = subprocess.call([sys.executable, "-m", mod])
        if rc != 0:
            raise SystemExit(f"Step {mod} failed with exit code {rc}")
        print(f"--> Finished {mod} in {time.time()-t0:.1f}s", flush=True)
    print(f"\nALL {len(STEPS)} PIPELINE STEPS COMPLETE in {(time.time()-t_all)/60:.1f} min!", flush=True)

if __name__ == "__main__":
    main()

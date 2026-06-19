"""Sanity check: can GIN and QGNN beat the ~75% majority baseline on full data
with a realistic epoch budget? Run before launching the full matrix."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from torch_geometric.loader import DataLoader
from common.config import load_auto_config
from common.data import load_processed
from common.seeds import seed_everything
from experiments.train import TrainConfig, train_model
from models.classical.gnn import build_classical
from models.quantum.qgnn import build_qgnn

cfg = load_auto_config()
graphs, manifest = load_processed()
inf = manifest["meta"]["n_features"]
sp = manifest["splits"]
tr = DataLoader([graphs[i] for i in manifest["subsets"]["full"]], batch_size=16, shuffle=True)
va = DataLoader([graphs[i] for i in sp["val"]], batch_size=16)
te = DataLoader([graphs[i] for i in sp["test"]], batch_size=16)

# Majority baseline on test
import numpy as np
yte = np.array([int(graphs[i].y.item()) for i in sp["test"]])
maj = max(np.mean(yte), 1-np.mean(yte))
print(f"test majority-class baseline = {maj:.3f}  (n_test={len(yte)})")

tcfg = TrainConfig(lr=0.02, max_epochs=100, patience=30, class_weighted=True, verbose=False)

for name, builder, kw in [
    ("GIN[h16_L2]", build_classical, dict(conv="gin", hidden_dim=16, n_layers=2)),
    ("GCN[h16_L2]", build_classical, dict(conv="gcn", hidden_dim=16, n_layers=2)),
    ("QGNN[L2_ru1_small]", build_qgnn, dict(n_layers=2, n_reupload=1, init_scheme="small")),
]:
    seed_everything(0)
    m = builder(inf, **kw)
    r = train_model(m, tr, va, te, tcfg)
    print(f"{name:22s} params={r['params']:4d} epochs={r['epochs_run']:3d} "
          f"test_acc={r['test_acc']:.3f} f1={r['test_f1']:.3f} auc={r['test_auc']:.3f} "
          f"grad_var={r['mean_grad_var']}")

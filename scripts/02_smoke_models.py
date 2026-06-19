"""Quick smoke test: both models forward+backward on a real MUTAG batch, and a
few training epochs each, to catch shape/autograd bugs before the full matrix.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from common.config import load_auto_config  # noqa: E402
from common.data import load_processed  # noqa: E402
from common.seeds import seed_everything  # noqa: E402
from experiments.train import TrainConfig, train_model  # noqa: E402
from models.classical.gnn import build_classical  # noqa: E402
from models.quantum.qgnn import build_qgnn  # noqa: E402


def subset_loaders(graphs, manifest, n_train=16):
    splits = manifest["splits"]
    tr = [graphs[i] for i in splits["train"][:n_train]]
    va = [graphs[i] for i in splits["val"][:8]]
    te = [graphs[i] for i in splits["test"][:8]]
    return (DataLoader(tr, batch_size=8, shuffle=True),
            DataLoader(va, batch_size=8),
            DataLoader(te, batch_size=8))


def main() -> int:
    seed_everything(0)
    cfg = load_auto_config()
    graphs, manifest = load_processed()
    in_features = manifest["meta"]["n_features"]
    print(f"Loaded {len(graphs)} graphs, in_features={in_features}, "
          f"backend={cfg.backend}")

    tr, va, te = subset_loaders(graphs, manifest)
    tcfg = TrainConfig(lr=0.02, max_epochs=4, patience=10, log_grad_var=True,
                       verbose=True)

    for name, builder, kw in [
        ("GCN", build_classical, dict(conv="gcn", hidden_dim=16, n_layers=2)),
        ("GIN", build_classical, dict(conv="gin", hidden_dim=16, n_layers=2)),
        ("QGNN", build_qgnn, dict(n_layers=2, n_reupload=1, backend=cfg.backend,
                                  diff_method=cfg.diff_method, init_scheme="small")),
    ]:
        print(f"\n=== {name} ===")
        model = builder(in_features, **kw)
        print(f"  params = {model.count_parameters()}")
        if name == "QGNN":
            print(f"  circuit_stats(graph0) = {model.circuit_stats(graphs[0])}")
        res = train_model(model, tr, va, te, tcfg)
        print(f"  -> test_acc={res['test_acc']:.3f} f1={res['test_f1']:.3f} "
              f"auc={res['test_auc']:.3f} mean_epoch={res['mean_epoch_time_s']:.3f}s "
              f"mean_grad_var={res['mean_grad_var']}")

    print("\nSmoke test complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

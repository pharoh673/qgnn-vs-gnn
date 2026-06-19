"""Phase 1 entry point — build and persist reproducible dataset splits.

Loads MUTAG (filtered to the Phase-0 qubit cap) or the synthetic fallback,
builds stratified 60/20/20 splits and nested training subsets, and saves
everything to data/ so every later run reads identical indices.

Run:  python scripts/01_build_data.py [--seed N]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import load_auto_config  # noqa: E402
from common.data import (  # noqa: E402
    load_graphs, make_splits, nested_subsets, save_processed,
)
from common.seeds import seed_everything  # noqa: E402

MASTER_SEED = 12345


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=MASTER_SEED)
    args = parser.parse_args()

    seed_everything(args.seed)
    cfg = load_auto_config()
    cap = cfg.qubit_cap
    print(f"Phase 1 — building data (qubit_cap={cap}, master_seed={args.seed})")

    graphs, meta, info = load_graphs(cap, args.seed)
    print("\n--- Dataset ---")
    print(f"  source        : {meta.source}")
    if "kept" in info:
        print(f"  MUTAG filter  : kept {info['kept']}/{info['total']} "
              f"(dropped {info['dropped']} with n_nodes > {cap}; "
              f"raw node range {info['all_node_count_min']}-{info['all_node_count_max']})")
    if "fallback_reason" in info:
        print(f"  FALLBACK      : {info['fallback_reason']}")
    print(f"  n_graphs      : {meta.n_graphs}")
    print(f"  n_features    : {meta.n_features}")
    print(f"  node counts   : min {meta.node_count_min}, max {meta.node_count_max}, "
          f"mean {meta.node_count_mean}")
    print(f"  class balance : {meta.class_balance}")

    labels = [int(g.y.item()) for g in graphs]
    splits = make_splits(labels, args.seed)
    print("\n--- Splits (stratified 60/20/20) ---")
    for name, idx in splits.items():
        cls = [labels[i] for i in idx]
        print(f"  {name:5s}: n={len(idx):4d}  class balance={[cls.count(c) for c in set(labels)]}")

    subsets = nested_subsets(splits["train"], labels, args.seed)
    print("\n--- Nested training subsets (learning-curve axis) ---")
    for name, idx in subsets.items():
        cls = [labels[i] for i in idx]
        print(f"  N={name:5s}: n={len(idx):4d}  class balance={[cls.count(c) for c in set(labels)]}")

    manifest_path = save_processed(graphs, meta, splits, subsets, info)
    print(f"\nSaved: {manifest_path.relative_to(ROOT)} and data/graphs.pt")
    print("Phase 1 complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

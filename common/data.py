"""Phase 1 — dataset loading, filtering, splitting.

Primary dataset: MUTAG (TUDataset via PyG), 188 molecular graphs, binary labels.
Graphs are filtered to n_nodes <= qubit_cap because the QGNN uses one qubit per
node. If too few survive (<60) OR MUTAG cannot be obtained offline, we fall back
to a synthetic Erdos-Renyi vs Barabasi-Albert classification task whose classes
differ in degree distribution.

Both models consume the SAME node features and the SAME splits — that is the
basis of the fair comparison. We save split index lists (and synthetic graphs)
so any run is exactly reproducible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .config import DATA_DIR

MIN_SURVIVORS = 60          # below this, fall back to synthetic
SUBSET_SIZES = [10, 20, 40, 80]   # 'full' is appended at build time


@dataclass
class DatasetMeta:
    source: str                 # 'MUTAG' or 'synthetic'
    n_graphs: int
    n_features: int
    qubit_cap: int
    node_count_min: int
    node_count_max: int
    node_count_mean: float
    class_balance: List[int]    # count per class
    notes: str = ""


# ---------------------------------------------------------------------------
# MUTAG
# ---------------------------------------------------------------------------
def _load_mutag(qubit_cap: int) -> Tuple[Optional[list], dict]:
    """Return (filtered list[Data], info). Returns (None, info) on failure."""
    info: dict = {"attempted": "MUTAG"}
    try:
        from torch_geometric.datasets import TUDataset

        raw = TUDataset(root=str(DATA_DIR / "TUDataset"), name="MUTAG")
    except Exception as exc:  # noqa: BLE001 - offline / download failure
        info["error"] = f"{type(exc).__name__}: {exc}"
        return None, info

    all_counts = [int(g.num_nodes) for g in raw]
    kept = [g.clone() for g in raw if int(g.num_nodes) <= qubit_cap]
    info.update(
        total=len(raw),
        kept=len(kept),
        dropped=len(raw) - len(kept),
        all_node_count_min=min(all_counts),
        all_node_count_max=max(all_counts),
    )
    return kept, info


# ---------------------------------------------------------------------------
# Synthetic fallback: ER vs BA
# ---------------------------------------------------------------------------
def _structural_features(g_nx) -> np.ndarray:
    """Per-node features: [normalized degree, clustering coefficient]."""
    import networkx as nx

    n = g_nx.number_of_nodes()
    deg = dict(g_nx.degree())
    clust = nx.clustering(g_nx)
    feats = np.zeros((n, 2), dtype=np.float32)
    denom = max(n - 1, 1)
    for i in range(n):
        feats[i, 0] = deg.get(i, 0) / denom      # normalized degree
        feats[i, 1] = clust.get(i, 0.0)           # clustering coefficient
    return feats


def _make_synthetic(qubit_cap: int, seed: int, per_class: int = 100) -> Tuple[list, dict]:
    """Two classes of graphs distinguishable by structure (ER class 0, BA class 1)."""
    import networkx as nx
    from torch_geometric.utils import from_networkx

    rng = np.random.default_rng(seed)
    n_min, n_max = 4, qubit_cap
    graphs: list = []

    def add(g_nx, label: int) -> None:
        # relabel nodes 0..n-1 for stable indexing
        g_nx = nx.convert_node_labels_to_integers(g_nx)
        x = torch.tensor(_structural_features(g_nx), dtype=torch.float32)
        data = from_networkx(g_nx)
        data.x = x
        data.y = torch.tensor([label], dtype=torch.long)
        # strip any stray attributes from_networkx may add
        for attr in list(data.keys()):
            if attr not in ("x", "y", "edge_index"):
                delattr(data, attr)
        graphs.append(data)

    for _ in range(per_class):
        n = int(rng.integers(n_min, n_max + 1))
        # Class 0: Erdos-Renyi (roughly homogeneous degree)
        p = float(rng.uniform(0.25, 0.45))
        g0 = nx.erdos_renyi_graph(n, p, seed=int(rng.integers(1 << 31)))
        if g0.number_of_edges() == 0:
            g0.add_edge(0, min(1, n - 1))
        add(g0, 0)

        # Class 1: Barabasi-Albert (hub-heavy, heavy-tailed degree)
        m = int(rng.integers(1, max(2, min(3, n - 1)) + 1))
        m = max(1, min(m, n - 1))
        g1 = nx.barabasi_albert_graph(n, m, seed=int(rng.integers(1 << 31)))
        add(g1, 1)

    info = {"attempted": "synthetic", "per_class": per_class,
            "n_min": n_min, "n_max": n_max}
    return graphs, info


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_graphs(qubit_cap: int, seed: int) -> Tuple[list, DatasetMeta, dict]:
    """Load MUTAG (filtered) or synthetic fallback. Returns (graphs, meta, info)."""
    graphs, info = _load_mutag(qubit_cap)
    used_synthetic = False
    if graphs is None or len(graphs) < MIN_SURVIVORS:
        reason = ("MUTAG unavailable" if graphs is None
                  else f"only {len(graphs)} graphs survive n_nodes<={qubit_cap} "
                       f"(<{MIN_SURVIVORS})")
        syn, syn_info = _make_synthetic(qubit_cap, seed)
        info["fallback_reason"] = reason
        info["synthetic"] = syn_info
        graphs = syn
        used_synthetic = True

    counts = [int(g.num_nodes) for g in graphs]
    labels = [int(g.y.item()) for g in graphs]
    n_classes = len(set(labels))
    balance = [labels.count(c) for c in range(n_classes)]
    meta = DatasetMeta(
        source="synthetic" if used_synthetic else "MUTAG",
        n_graphs=len(graphs),
        n_features=int(graphs[0].x.size(1)),
        qubit_cap=qubit_cap,
        node_count_min=min(counts),
        node_count_max=max(counts),
        node_count_mean=round(float(np.mean(counts)), 2),
        class_balance=balance,
        notes=info.get("fallback_reason", "MUTAG filtered, no fallback needed"),
    )
    return graphs, meta, info


def make_splits(labels: List[int], seed: int,
                train_frac: float = 0.6, val_frac: float = 0.2) -> dict:
    """Stratified train/val/test index split with a fixed master seed."""
    idx = np.arange(len(labels))
    y = np.asarray(labels)
    # First carve out test, then split remainder into train/val.
    test_frac = 1.0 - train_frac - val_frac
    train_val_idx, test_idx = train_test_split(
        idx, test_size=test_frac, stratify=y, random_state=seed)
    val_rel = val_frac / (train_frac + val_frac)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_rel, stratify=y[train_val_idx],
        random_state=seed)
    return {
        "train": train_idx.tolist(),
        "val": val_idx.tolist(),
        "test": test_idx.tolist(),
    }


def nested_subsets(train_idx: List[int], labels: List[int], seed: int) -> dict:
    """Nested training subsets N in {10,20,40,80,full} with 10 ⊂ 20 ⊂ ... ⊂ full.

    Prefixes of a single seeded shuffle guarantee nesting; class balance is
    approximate (documented asymmetry, acceptable for learning curves).
    """
    rng = np.random.default_rng(seed)
    order = np.array(train_idx)
    rng.shuffle(order)
    subsets = {}
    full_n = len(order)
    for n in SUBSET_SIZES:
        if n <= full_n:
            subsets[str(n)] = order[:n].tolist()
    subsets["full"] = order.tolist()
    return subsets


def save_processed(graphs: list, meta: DatasetMeta, splits: dict,
                   subsets: dict, info: dict, out_dir: Path = DATA_DIR) -> Path:
    """Persist splits, subsets, meta, and (if synthetic) the graphs themselves."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "meta": asdict(meta),
        "splits": splits,
        "subsets": subsets,
        "load_info": info,
    }
    manifest_path = out_dir / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    # Persist the actual graph tensors so loads are deterministic regardless of
    # download state (essential for the synthetic fallback).
    torch.save(graphs, out_dir / "graphs.pt")
    return manifest_path


def load_processed(out_dir: Path = DATA_DIR) -> Tuple[list, dict]:
    """Reload saved graphs + manifest for a reproducible run."""
    graphs = torch.load(out_dir / "graphs.pt", weights_only=False)
    with open(out_dir / "dataset_manifest.json", "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    return graphs, manifest

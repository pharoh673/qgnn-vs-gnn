"""Phase 4 — experiment matrix runner.

Drives the controlled sweep from configs/experiments.yaml: for each
(model, capacity config, init scheme, training-subset N, seed) it trains via the
shared loop and records one results row. Cells are cached to results/cache/ so
reruns are cheap and incremental.

Profiles:
  --profile full   : the full matrix (default)
  --profile smoke  : a tiny 1-seed validation pass (run this first)

Usage:
  python experiments/run.py --profile smoke
  python experiments/run.py --profile full
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from common.config import RESULTS_DIR, CONFIGS_DIR, load_auto_config  # noqa: E402
from common.data import load_processed, make_splits, nested_subsets  # noqa: E402
from common.seeds import seed_everything  # noqa: E402
from experiments.train import TrainConfig, train_model  # noqa: E402
from models.classical.gnn import build_classical, fit_hidden_dim_for_params  # noqa: E402
from models.quantum.qgnn import build_qgnn  # noqa: E402

import yaml  # noqa: E402

CACHE_DIR = RESULTS_DIR / "cache"
HISTORY_DIR = RESULTS_DIR / "histories"


# --------------------------------------------------------------------------- io
def _cache_key(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def _load_cell(key: str) -> Optional[dict]:
    p = CACHE_DIR / f"{key}.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return None


def _save_cell(key: str, result: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_DIR / f"{key}.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh)


# ----------------------------------------------------------------- model build
def build_model(builder: str, in_features: int, kwargs: dict, seed: int):
    kwargs = dict(kwargs)
    if builder == "classical":
        return build_classical(in_features, **kwargs)
    if builder == "quantum":
        kwargs.setdefault("init_seed", seed)
        return build_qgnn(in_features, **kwargs)
    raise ValueError(f"unknown builder '{builder}'")


def qgnn_param_count(in_features: int, qkw: dict) -> int:
    m = build_qgnn(in_features, **{k: v for k, v in qkw.items()
                                   if k in ("n_layers", "n_reupload")})
    return m.count_parameters()


# ------------------------------------------------------------------- one cell
def run_cell(builder: str, model_label: str, model_kwargs: dict,
             subset_name: str, seed: int, train_cfg: TrainConfig,
             graphs, manifest, in_features: int,
             extra_cols: dict) -> dict:
    payload = {
        "builder": builder, "label": model_label, "kwargs": model_kwargs,
        "subset": subset_name, "seed": seed,
        "train": train_cfg.__dict__,
        # Dataset signature so a cap/feature change invalidates the cache.
        "dataset": {"cap": manifest["meta"]["qubit_cap"],
                    "n_graphs": manifest["meta"]["n_graphs"],
                    "source": manifest["meta"]["source"]},
    }
    key = _cache_key(payload)
    cached = _load_cell(key)
    if cached is not None:
        cached["_cached"] = True
        return cached

    seed_everything(seed)
    # Per-seed split: each seed is a different stratified train/val/test partition
    # (and matching nested subsets), so averaging over seeds captures BOTH data
    # and init variance — essential for honest error bars on this tiny dataset.
    labels = [int(g.y.item()) for g in graphs]
    splits = make_splits(labels, seed)
    subsets = nested_subsets(splits["train"], labels, seed)
    if subset_name not in subsets:
        # requested N larger than this seed's train set -> use full
        subset_name = "full"
    train_idx = subsets[subset_name]
    tr = DataLoader([graphs[i] for i in train_idx],
                    batch_size=train_cfg_batch(train_cfg), shuffle=True)
    va = DataLoader([graphs[i] for i in splits["val"]],
                    batch_size=train_cfg_batch(train_cfg))
    te = DataLoader([graphs[i] for i in splits["test"]],
                    batch_size=train_cfg_batch(train_cfg))

    model = build_model(builder, in_features, model_kwargs, seed)

    circ = {}
    if builder == "quantum":
        circ = model.circuit_stats(graphs[train_idx[0]])

    t0 = time.perf_counter()
    res = train_model(model, tr, va, te, train_cfg)
    res["wall_s"] = time.perf_counter() - t0

    row = {
        "builder": builder,
        "model": model_label,
        "subset_N": subset_name,
        "n_train": len(train_idx),
        "seed": seed,
        "params": res["params"],
        "qubits": circ.get("n_qubits"),
        "circuit_depth": circ.get("circuit_depth"),
        "two_qubit_gates": circ.get("two_qubit_gates"),
        "epochs_run": res["epochs_run"],
        "total_train_time_s": res["total_train_time_s"],
        "mean_epoch_time_s": res["mean_epoch_time_s"],
        "time_to_target_s": res["time_to_target_s"],
        "train_acc": res["train_acc"],
        "val_acc": res["val_acc"],
        "test_acc": res["test_acc"],
        "test_f1": res["test_f1"],
        "test_auc": res["test_auc"],
        "mean_grad_var": res["mean_grad_var"],
        **extra_cols,
    }
    result = {"row": row, "history": res["history"], "key": key}
    _save_cell(key, result)

    # Persist history separately for convergence plots.
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_DIR / f"{key}.json", "w", encoding="utf-8") as fh:
        json.dump({"row": row, "history": res["history"]}, fh)

    result["_cached"] = False
    return result


def train_cfg_batch(cfg: TrainConfig) -> int:
    return getattr(cfg, "_batch_size", 16)


# ------------------------------------------------------- parallel worker pool
# Cells are independent, so we parallelize at the CELL level across processes
# (no autograd-across-threads risk). Each worker loads the graphs once and pins
# itself to a single compute thread so N workers don't oversubscribe the cores.
_WORKER: Dict[str, object] = {}


def _worker_init(train_params: dict, batch_size: int) -> None:
    import torch
    torch.set_num_threads(1)  # one BLAS/lightning thread per worker
    graphs, manifest = load_processed()
    base_train = TrainConfig(**train_params)
    setattr(base_train, "_batch_size", batch_size)
    _WORKER["graphs"] = graphs
    _WORKER["manifest"] = manifest
    _WORKER["in_features"] = manifest["meta"]["n_features"]
    _WORKER["train"] = base_train


def _worker_task(task: tuple) -> dict:
    builder, label, kwargs, subset_name, seed, extra = task
    res = run_cell(builder, label, kwargs, subset_name, seed,
                   _WORKER["train"], _WORKER["graphs"], _WORKER["manifest"],
                   _WORKER["in_features"], extra)
    return {"row": res["row"], "cached": res.get("_cached", False)}


# ----------------------------------------------------------------- the matrix
def expand_profile(spec: dict, profile: str) -> dict:
    """Merge the base config with a profile (smoke overrides base)."""
    base = json.loads(json.dumps(spec))  # deep copy
    if profile == "smoke":
        smoke = base.get("smoke", {})
        base["seeds"] = smoke.get("seeds", base["seeds"])
        base["data_subsets"] = smoke.get("data_subsets", base["data_subsets"])
        base["train"].update(smoke.get("train", {}))
        if "models" in smoke:
            merged = {}
            for name, mspec in smoke["models"].items():
                merged[name] = dict(base["models"][name])
                merged[name].update(mspec)
            base["models"] = merged
    return base


def iter_cells(cfg: dict, in_features: int):
    """Yield (builder, label, kwargs, init_label, extra_cols) model variants."""
    for name, mspec in cfg["models"].items():
        builder = mspec["builder"]
        grid = mspec["grid"]
        if builder == "classical":
            conv = mspec.get("conv", "gin")
            for g in grid:
                kw = {"conv": conv, **g}
                label = f"{name}[h{g['hidden_dim']}_L{g['n_layers']}]"
                yield builder, label, kw, {"conv": conv, "init": ""}
            if mspec.get("match_qgnn"):
                # Parameter-matched point: size hidden_dim to the QGNN's params.
                qkw = cfg["models"]["qgnn"]["grid"][1]  # mid QGNN config
                target = qgnn_param_count(in_features, qkw)
                n_layers = 2
                h = fit_hidden_dim_for_params(in_features, target, conv=conv,
                                              n_layers=n_layers)
                kw = {"conv": conv, "hidden_dim": h, "n_layers": n_layers}
                label = f"{name}[matched_h{h}]"
                yield builder, label, kw, {"conv": conv, "init": "matched"}
        elif builder == "quantum":
            inits = mspec.get("init_schemes", ["small"])
            for g in grid:
                for init in inits:
                    kw = {**g, "init_scheme": init}
                    label = f"qgnn[L{g['n_layers']}_ru{g['n_reupload']}_{init}]"
                    yield builder, label, kw, {"conv": "", "init": init}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["full", "smoke"], default="full")
    parser.add_argument("--config", default=str(CONFIGS_DIR / "experiments.yaml"))
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel worker processes (cell-level). "
                             "Default 1 (sequential). Try ~10 on a 16-core box.")
    args = parser.parse_args()
    # Pin per-process compute threads BEFORE the pool spawns (children inherit),
    # so `jobs` workers x threads doesn't oversubscribe the cores.
    if args.jobs > 1:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[var] = "1"

    with open(args.config, "r", encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    cfg = expand_profile(spec, args.profile)

    auto = load_auto_config()
    graphs, manifest = load_processed()
    in_features = manifest["meta"]["n_features"]
    available_subsets = list(manifest["subsets"].keys())
    subsets = [str(s) for s in cfg["data_subsets"] if str(s) in available_subsets]

    t = cfg["train"]
    base_train = TrainConfig(
        lr=t["lr"], weight_decay=t.get("weight_decay", 0.0),
        max_epochs=t["max_epochs"], patience=t["patience"],
        grad_clip=t.get("grad_clip", 1.0), target_acc=t.get("target_acc", 0.8),
        log_grad_var=True, verbose=False)
    setattr(base_train, "_batch_size", t.get("batch_size", 16))

    cells = list(iter_cells(cfg, in_features))
    seeds = cfg["seeds"]
    tasks = [(builder, label, kwargs, subset_name, seed, extra)
             for (builder, label, kwargs, extra) in cells
             for subset_name in subsets
             for seed in seeds]
    total = len(tasks)
    print(f"Profile={args.profile}: {len(cells)} model variants x "
          f"{len(subsets)} subsets x {len(seeds)} seeds = {total} cells "
          f"| jobs={args.jobs}")
    print(f"Subsets: {subsets} | seeds: {seeds}")

    rows: List[dict] = []
    t_start = time.perf_counter()

    def _log(done, row, cached):
        tag = "cache" if cached else "ran  "
        el = time.perf_counter() - t_start
        print(f"  [{done:3d}/{total}] {tag} {row['model']:28s} "
              f"N={row['subset_N']:4s} seed={row['seed']} -> "
              f"test_acc={row['test_acc']:.3f} params={row['params']:4d} "
              f"epoch_t={row['mean_epoch_time_s']:.3f}s  ({el:.0f}s elapsed)",
              flush=True)

    if args.jobs > 1:
        train_params = {k: getattr(base_train, k) for k in
                        ("lr", "weight_decay", "max_epochs", "patience",
                         "grad_clip", "target_acc", "class_weighted",
                         "log_grad_var", "verbose")}
        batch_size = train_cfg_batch(base_train)
        done = 0
        with ProcessPoolExecutor(
                max_workers=args.jobs, initializer=_worker_init,
                initargs=(train_params, batch_size)) as ex:
            futures = [ex.submit(_worker_task, t) for t in tasks]
            for fut in as_completed(futures):
                out = fut.result()
                done += 1
                rows.append(out["row"])
                _log(done, out["row"], out["cached"])
    else:
        for done, t in enumerate(tasks, 1):
            builder, label, kwargs, subset_name, seed, extra = t
            res = run_cell(builder, label, kwargs, subset_name, seed,
                           base_train, graphs, manifest, in_features, extra)
            rows.append(res["row"])
            _log(done, res["row"], res.get("_cached", False))

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / ("results_smoke.csv" if args.profile == "smoke"
                         else "results.csv")
    df.to_csv(out, index=False)
    print(f"\nWrote {out.relative_to(ROOT)} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

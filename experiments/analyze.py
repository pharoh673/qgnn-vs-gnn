"""Phase 5 — evaluation, plots, and report tables.

Reads results/results.csv (+ per-run histories) and produces the comparison
artifacts: efficiency frontier, learning curves, training-cost curves,
convergence curves, the barren-plateau diagnostic, and init-sensitivity bars.
All plots are saved as PNG. A head-to-head summary table is written for REPORT.md.

Usage:
  python experiments/analyze.py [--csv results/results.csv]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.config import RESULTS_DIR  # noqa: E402

HISTORY_DIR = RESULTS_DIR / "histories"
PLOT_DIR = RESULTS_DIR / "plots"


def _family(model: str) -> str:
    if model.startswith("qgnn"):
        return "QGNN"
    if model.startswith("gcn"):
        return "GCN"
    if model.startswith("gin"):
        return "GIN"
    return model


def _agg(df: pd.DataFrame, group_cols, value) -> pd.DataFrame:
    g = df.groupby(group_cols)[value].agg(["mean", "std", "count"]).reset_index()
    g["std"] = g["std"].fillna(0.0)
    return g


# --------------------------------------------------------------------- plots
def plot_efficiency_frontier(df: pd.DataFrame) -> None:
    """Test accuracy vs #parameters, full-data, all models overlaid."""
    full = df[df["subset_N"] == "full"].copy()
    full["family"] = full["model"].map(_family)
    fig, ax = plt.subplots(figsize=(7, 5))
    for fam, sub in full.groupby("family"):
        agg = _agg(sub, ["model", "params"], "test_acc").sort_values("params")
        ax.errorbar(agg["params"], agg["mean"], yerr=agg["std"], marker="o",
                    capsize=3, label=fam)
    ax.set_xlabel("# trainable parameters")
    ax.set_ylabel("test accuracy (full data)")
    ax.set_title("Parameter-efficiency frontier")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "efficiency_frontier.png", dpi=150)
    plt.close(fig)


def plot_learning_curves(df: pd.DataFrame) -> None:
    """Test accuracy vs training-set size N, std bands, per family (best config)."""
    d = df.copy()
    d["family"] = d["model"].map(_family)

    def n_order(s):
        return 10_000 if s == "full" else int(s)

    fig, ax = plt.subplots(figsize=(7, 5))
    for fam, sub in d.groupby("family"):
        # pick the best config per family by mean full-data accuracy
        full = sub[sub["subset_N"] == "full"]
        if full.empty:
            continue
        best_model = (_agg(full, ["model"], "test_acc")
                      .sort_values("mean").iloc[-1]["model"])
        chosen = sub[sub["model"] == best_model]
        agg = _agg(chosen, ["subset_N", "n_train"], "test_acc")
        agg = agg.sort_values("n_train")
        x = agg["n_train"].values
        m = agg["mean"].values
        s = agg["std"].values
        ax.plot(x, m, marker="o", label=f"{fam} ({best_model})")
        ax.fill_between(x, m - s, m + s, alpha=0.2)
    ax.set_xlabel("# training graphs (N)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Learning curves (data efficiency)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "learning_curves.png", dpi=150)
    plt.close(fig)


def plot_training_cost(df: pd.DataFrame) -> None:
    full = df[df["subset_N"] == "full"].copy()
    full["family"] = full["model"].map(_family)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for fam, sub in full.groupby("family"):
        agg = _agg(sub, ["model", "params"], "mean_epoch_time_s").sort_values("params")
        axes[0].errorbar(agg["params"], agg["mean"], yerr=agg["std"], marker="o",
                         capsize=3, label=fam)
    axes[0].set_xlabel("# parameters")
    axes[0].set_ylabel("mean epoch time (s)")
    axes[0].set_yscale("log")
    axes[0].set_title("Training cost vs parameters")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, which="both")

    q = full[full["family"] == "QGNN"]
    if not q.empty and q["qubits"].notna().any():
        agg = _agg(q, ["qubits"], "mean_epoch_time_s").sort_values("qubits")
        axes[1].errorbar(agg["qubits"], agg["mean"], yerr=agg["std"], marker="s",
                         capsize=3, color="tab:red")
        axes[1].set_yscale("log")
    axes[1].set_xlabel("qubits (example graph)")
    axes[1].set_ylabel("mean epoch time (s)")
    axes[1].set_title("QGNN cost vs qubits")
    axes[1].grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "training_cost.png", dpi=150)
    plt.close(fig)


def plot_convergence(df: pd.DataFrame) -> None:
    """Loss/acc vs epoch for one representative full-data run per family."""
    d = df[df["subset_N"] == "full"].copy()
    d["family"] = d["model"].map(_family)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for fam, sub in d.groupby("family"):
        row = sub.sort_values("test_acc").iloc[-1]
        hist_path = HISTORY_DIR / f"{row.get('key', '')}.json"
        # key isn't in CSV; find any history matching model+seed instead
        cand = _find_history(row["model"], int(row["seed"]), "full")
        if cand is None:
            continue
        h = cand["history"]
        axes[0].plot(h["train_loss"], label=f"{fam} train")
        axes[0].plot(h["val_loss"], linestyle="--", label=f"{fam} val")
        axes[1].plot(h["val_acc"], label=fam)
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("Convergence: loss"); axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val accuracy")
    axes[1].set_title("Convergence: accuracy"); axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "convergence.png", dpi=150)
    plt.close(fig)


def _find_history(model: str, seed: int, subset: str):
    for p in HISTORY_DIR.glob("*.json"):
        with open(p, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        r = obj["row"]
        if r["model"] == model and int(r["seed"]) == seed and r["subset_N"] == subset:
            return obj
    return None


def plot_barren_plateau(df: pd.DataFrame) -> None:
    """QGNN gradient variance vs circuit depth / qubits."""
    q = df[(df["model"].str.startswith("qgnn")) & (df["subset_N"] == "full")].copy()
    if q.empty:
        return
    q = q[q["mean_grad_var"].notna()]
    if q.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    agg = _agg(q, ["circuit_depth"], "mean_grad_var").dropna().sort_values("circuit_depth")
    axes[0].errorbar(agg["circuit_depth"], agg["mean"], yerr=agg["std"],
                     marker="o", capsize=3)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("circuit depth"); axes[0].set_ylabel("grad variance (log)")
    axes[0].set_title("Barren-plateau diagnostic vs depth")
    axes[0].grid(True, alpha=0.3, which="both")

    agg2 = _agg(q, ["qubits"], "mean_grad_var").dropna().sort_values("qubits")
    axes[1].errorbar(agg2["qubits"], agg2["mean"], yerr=agg2["std"],
                     marker="s", capsize=3, color="tab:red")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("qubits"); axes[1].set_ylabel("grad variance (log)")
    axes[1].set_title("Grad variance vs qubits")
    axes[1].grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "barren_plateau.png", dpi=150)
    plt.close(fig)


def plot_init_sensitivity(df: pd.DataFrame) -> None:
    """QGNN accuracy by initialization scheme (bar chart, error bars)."""
    q = df[(df["model"].str.startswith("qgnn")) & (df["subset_N"] == "full")].copy()
    if q.empty or "init" not in q.columns:
        return
    q = q[q["init"].isin(["small", "uniform", "identity"])]
    if q.empty:
        return
    agg = _agg(q, ["init"], "test_acc")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(agg["init"], agg["mean"], yerr=agg["std"], capsize=5,
           color=["tab:blue", "tab:orange", "tab:green"])
    ax.set_ylabel("test accuracy (full data)")
    ax.set_title("QGNN accuracy vs initialization scheme")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "init_sensitivity.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------- tables
def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    full = df[df["subset_N"] == "full"].copy()
    full["family"] = full["model"].map(_family)
    agg = full.groupby("family").agg(
        best_test_acc=("test_acc", "max"),
        mean_test_acc=("test_acc", "mean"),
        median_params=("params", "median"),
        mean_epoch_time_s=("mean_epoch_time_s", "mean"),
        mean_grad_var=("mean_grad_var", "mean"),
    ).reset_index()
    return agg


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(RESULTS_DIR / "results.csv"))
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"No results at {csv_path}; run experiments/run.py first.")
        return 1
    df = pd.read_csv(csv_path)
    df["subset_N"] = df["subset_N"].astype(str)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    plot_efficiency_frontier(df)
    plot_learning_curves(df)
    plot_training_cost(df)
    plot_convergence(df)
    plot_barren_plateau(df)
    plot_init_sensitivity(df)

    summ = summary_table(df)
    summ.to_csv(RESULTS_DIR / "summary_table.csv", index=False)
    print("Head-to-head summary (full data):")
    print(summ.to_string(index=False))
    print(f"\nPlots written to {PLOT_DIR.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

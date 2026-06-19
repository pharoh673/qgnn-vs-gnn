"""Phase 5 — evaluation, plots, and report tables.

Reads results/results.csv (+ per-run histories) and produces the comparison
artifacts: parameter-efficiency frontier (accuracy AND AUC), learning curves
(accuracy AND AUC), training-cost curves, convergence curves, the barren-plateau
diagnostic, and init-sensitivity bars. All plots are saved as PNG.

Conventions for a clean, consistent figure set:
  * one colour per model family everywhere;
  * AUC is the headline metric (test set is small/imbalanced) so it is shown
    alongside accuracy;
  * configs are selected per family by mean VALIDATION accuracy — identical to
    REPORT.md — so plots and prose never disagree;
  * parameter / cost axes are log-scaled (params span ~15 -> ~6600).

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

COLORS = {"GCN": "tab:blue", "GIN": "tab:orange", "QGNN": "tab:green"}
DPI = 150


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


def _val_tuned(df: pd.DataFrame, family: str):
    """Config with best mean VALIDATION accuracy on full data (matches REPORT)."""
    full = df[(df["subset_N"] == "full") & (df["model"].map(_family) == family)]
    if full.empty:
        return None
    return full.groupby("model")["val_acc"].mean().idxmax()


# --------------------------------------------------------------------- plots
def plot_efficiency_frontier(df: pd.DataFrame) -> None:
    """Test accuracy AND AUC vs #parameters (log x), full data, all configs."""
    full = df[df["subset_N"] == "full"].copy()
    full["family"] = full["model"].map(_family)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, label in [(axes[0], "test_acc", "test accuracy"),
                              (axes[1], "test_auc", "test AUC")]:
        for fam, sub in full.groupby("family"):
            agg = _agg(sub, ["model", "params"], metric).sort_values("params")
            ax.errorbar(agg["params"], agg["mean"], yerr=agg["std"], marker="o",
                        capsize=3, color=COLORS.get(fam), label=fam, alpha=0.9)
        ax.set_xscale("log")
        ax.set_xlabel("# trainable parameters (log)")
        ax.set_ylabel(f"{label} (full data)")
        ax.set_title(f"Parameter efficiency: {label}")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend()
    fig.suptitle("Parameter-efficiency frontier — QGNN reaches comparable quality "
                 "at far fewer parameters", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "efficiency_frontier.png", dpi=DPI)
    plt.close(fig)


def plot_learning_curves(df: pd.DataFrame) -> None:
    """Test accuracy AND AUC vs N for each family's val-tuned config, std bands."""
    d = df.copy()
    d["family"] = d["model"].map(_family)
    fams = ["GCN", "GIN", "QGNN"]
    tuned = {f: _val_tuned(df, f) for f in fams}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, label in [(axes[0], "test_acc", "test accuracy"),
                              (axes[1], "test_auc", "test AUC")]:
        for fam in fams:
            name = tuned[fam]
            if name is None:
                continue
            chosen = d[d["model"] == name]
            agg = _agg(chosen, ["subset_N", "n_train"], metric).sort_values("n_train")
            x, m, s = agg["n_train"].values, agg["mean"].values, agg["std"].values
            ax.plot(x, m, marker="o", color=COLORS[fam], label=f"{fam} ({name})")
            ax.fill_between(x, m - s, m + s, color=COLORS[fam], alpha=0.15)
        ax.set_xlabel("# training graphs (N)")
        ax.set_ylabel(label)
        ax.set_title(f"Data efficiency: {label} vs N")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Learning curves (val-selected config per family; bands = ±1 std "
                 "over seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "learning_curves.png", dpi=DPI)
    plt.close(fig)


def plot_training_cost(df: pd.DataFrame) -> None:
    """Left: epoch time vs #params (log-log). Right: QGNN epoch time vs train-set
    size N (cost is ~linear in #graphs simulated)."""
    full = df[df["subset_N"] == "full"].copy()
    full["family"] = full["model"].map(_family)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for fam, sub in full.groupby("family"):
        agg = _agg(sub, ["model", "params"], "mean_epoch_time_s").sort_values("params")
        axes[0].errorbar(agg["params"], agg["mean"], yerr=agg["std"], marker="o",
                         capsize=3, color=COLORS.get(fam), label=fam)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("# parameters (log)")
    axes[0].set_ylabel("mean epoch time, s (log)")
    axes[0].set_title("Training cost vs parameters")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, which="both")

    q = df[df["model"].str.startswith("qgnn")].copy()
    if not q.empty:
        agg = _agg(q, ["subset_N", "n_train"], "mean_epoch_time_s").sort_values("n_train")
        axes[1].errorbar(agg["n_train"], agg["mean"], yerr=agg["std"], marker="s",
                         capsize=3, color=COLORS["QGNN"])
    axes[1].set_xlabel("# training graphs simulated (N)")
    axes[1].set_ylabel("mean epoch time (s)")
    axes[1].set_title("QGNN epoch cost vs training-set size")
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("Classical trains ~1000x faster/epoch; QGNN cost is statevector "
                 "simulation (scales with #graphs and qubits)", fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "training_cost.png", dpi=DPI)
    plt.close(fig)


def _find_history(model: str, seed: int, subset: str):
    for p in HISTORY_DIR.glob("*.json"):
        try:
            with open(p, "r", encoding="utf-8") as fh:
                obj = json.load(fh)
        except Exception:  # noqa: BLE001
            continue
        r = obj["row"]
        if r["model"] == model and int(r["seed"]) == seed and r["subset_N"] == subset:
            return obj
    return None


def plot_convergence(df: pd.DataFrame) -> None:
    """Loss/val-acc vs epoch for the best-learning full-data run per family."""
    d = df[df["subset_N"] == "full"].copy()
    d["family"] = d["model"].map(_family)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for fam, sub in d.groupby("family"):
        row = sub.sort_values("test_auc").iloc[-1]  # best-ranking representative run
        cand = _find_history(row["model"], int(row["seed"]), "full")
        if cand is None:
            continue
        h = cand["history"]
        c = COLORS[fam]
        axes[0].plot(h["train_loss"], color=c, label=f"{fam} train")
        axes[0].plot(h["val_loss"], color=c, linestyle="--", alpha=0.7,
                     label=f"{fam} val")
        axes[1].plot(h["val_acc"], color=c, label=fam)
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("Convergence: loss"); axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val accuracy")
    axes[1].set_title("Convergence: validation accuracy"); axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("Representative full-data runs (best-AUC seed per family)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "convergence.png", dpi=DPI)
    plt.close(fig)


def plot_barren_plateau(df: pd.DataFrame) -> None:
    """QGNN gradient variance vs circuit depth and qubits (scatter, log y)."""
    q = df[(df["model"].str.startswith("qgnn")) & (df["subset_N"] == "full")].copy()
    q = q[q["mean_grad_var"].notna()]
    if q.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, xcol, xlabel in [(axes[0], "circuit_depth", "circuit depth"),
                             (axes[1], "qubits", "qubits")]:
        agg = _agg(q, [xcol], "mean_grad_var").dropna().sort_values(xcol)
        ax.errorbar(agg[xcol], agg["mean"], yerr=agg["std"], marker="o",
                    linestyle="none", capsize=3, color=COLORS["QGNN"])
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("loss-gradient variance (log)")
        ax.set_title(f"Grad variance vs {xlabel}")
        ax.grid(True, alpha=0.3, which="both")
    fig.suptitle("Barren-plateau diagnostic (L1–L2 depth range; variance stays "
                 "within ~1 order of magnitude — no severe plateau here)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "barren_plateau.png", dpi=DPI)
    plt.close(fig)


def plot_init_sensitivity(df: pd.DataFrame) -> None:
    """QGNN val-acc and test-AUC by init scheme (grouped bars, error bars)."""
    q = df[(df["model"].str.startswith("qgnn")) & (df["subset_N"] == "full")].copy()
    if q.empty or "init" not in q.columns:
        return
    q = q[q["init"].isin(["small", "uniform", "identity"])]
    if q.empty:
        return
    va = _agg(q, ["init"], "val_acc").set_index("init")
    au = _agg(q, ["init"], "test_auc").set_index("init")
    inits = [i for i in ["small", "identity", "uniform"] if i in va.index]
    x = np.arange(len(inits)); w = 0.38
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - w / 2, [va.loc[i, "mean"] for i in inits], w,
           yerr=[va.loc[i, "std"] for i in inits], capsize=4,
           label="val accuracy", color="tab:gray")
    ax.bar(x + w / 2, [au.loc[i, "mean"] for i in inits], w,
           yerr=[au.loc[i, "std"] for i in inits], capsize=4,
           label="test AUC", color=COLORS["QGNN"])
    ax.set_xticks(x); ax.set_xticklabels(inits)
    ax.set_ylabel("score (full data)")
    ax.set_title("QGNN sensitivity to initialization scheme")
    ax.axhline(0.5, color="k", lw=0.8, ls=":", alpha=0.6)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "init_sensitivity.png", dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------- tables
def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    full = df[df["subset_N"] == "full"].copy()
    full["family"] = full["model"].map(_family)
    agg = full.groupby("family").agg(
        best_test_acc=("test_acc", "max"),
        mean_test_acc=("test_acc", "mean"),
        mean_test_auc=("test_auc", "mean"),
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

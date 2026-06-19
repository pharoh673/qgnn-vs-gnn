"""Phase 5 (outreach) — a plain-language one-figure summary for non-experts.

Distils the head-to-head into a single shareable PNG: the parameter-efficiency
win, the simulation-speed cost, and the exponential cost-vs-qubits curve, in
everyday wording. Saves results/plots/plain_summary.png (embedded in README).

Run:  python scripts/05_plot_summary.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

GREEN = "#639922"   # quantum model
BLUE = "#378ADD"    # classical model
GRAY = "#5F5E5A"
AMBER = "#854F0B"

# Measured per-graph forward+backward time (ms) vs qubit count (= atoms).
ATOMS = [10, 11, 12, 13, 14, 15, 16, 17, 18]
TIME_MS = [7.6, 9.5, 11.7, 15.4, 22.8, 41.3, 83, 206, 526]


def card(ax, x, y, w, h, color):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
        linewidth=1.2, edgecolor=color, facecolor="white", mutation_aspect=1))


def main() -> int:
    fig = plt.figure(figsize=(10, 8.4))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    ax.text(0.4, 9.55, "Quantum vs standard graph neural network — in plain terms",
            fontsize=16, fontweight="bold", color="#222")
    ax.text(0.4, 9.18, "Classifying molecules (MUTAG dataset). Quality = AUC, "
            "0.5 is a coin flip, 1.0 is perfect.", fontsize=10.5, color=GRAY)

    # Two comparison cards.
    card(ax, 0.4, 6.7, 4.4, 2.1, GREEN)
    ax.text(0.7, 8.35, "Quantum-inspired model", fontsize=12, fontweight="bold",
            color=GREEN)
    ax.text(0.7, 7.55, "15", fontsize=40, fontweight="bold", color=GREEN,
            va="center")
    ax.text(2.0, 7.75, "tunable\nsettings", fontsize=11, color=GRAY, va="center")
    ax.text(0.7, 6.95, "Prediction quality (AUC): 0.77", fontsize=11.5, color="#222")

    card(ax, 5.2, 6.7, 4.4, 2.1, BLUE)
    ax.text(5.5, 8.35, "Standard model (GIN)", fontsize=12, fontweight="bold",
            color=BLUE)
    ax.text(5.5, 7.55, "1,235", fontsize=40, fontweight="bold", color="#222",
            va="center")
    ax.text(8.05, 7.75, "tunable\nsettings", fontsize=11, color=GRAY, va="center")
    ax.text(5.5, 6.95, "Prediction quality (AUC): 0.76", fontsize=11.5, color="#222")

    # Banner 1 — the win.
    ax.add_patch(FancyBboxPatch((0.4, 5.95), 9.2, 0.55,
                 boxstyle="round,pad=0.02,rounding_size=0.1",
                 linewidth=0, facecolor="#EAF3DE"))
    ax.text(5.0, 6.22, "Same prediction quality with about 80x fewer settings "
            "to tune", fontsize=12.5, fontweight="bold", color="#2E4A0A",
            ha="center", va="center")

    # Banner 2 — the catch.
    ax.add_patch(FancyBboxPatch((0.4, 5.25), 9.2, 0.55,
                 boxstyle="round,pad=0.02,rounding_size=0.1",
                 linewidth=0, facecolor="#FAEEDA"))
    ax.text(5.0, 5.52, "The catch: about 2,000x slower to train — a normal "
            "computer must SIMULATE the quantum circuit (not real quantum "
            "hardware)", fontsize=10.8, color=AMBER, ha="center", va="center")

    # Cost chart.
    cax = fig.add_axes([0.10, 0.07, 0.82, 0.36])
    cax.plot(ATOMS, TIME_MS, marker="o", color=GREEN, linewidth=2, markersize=5)
    cax.set_yscale("log")
    cax.set_xlabel("atoms in molecule  (= qubits simulated)", fontsize=10.5)
    cax.set_ylabel("time per molecule (ms, log)", fontsize=10.5)
    cax.set_title("Why it's slow: simulation cost roughly doubles with every atom",
                  fontsize=12, color="#222", pad=8)
    cax.grid(True, which="both", alpha=0.25)
    cax.annotate("8 ms", (10, 7.6), textcoords="offset points", xytext=(-2, 8),
                 fontsize=9, color=GRAY)
    cax.annotate("525 ms", (18, 526), textcoords="offset points", xytext=(-30, -14),
                 fontsize=9, color=GREEN, fontweight="bold")

    fig.text(0.10, 0.012, "Also reported honestly: no advantage with very little "
             "training data, and sensitivity to initialization. "
             "Full figures and method in REPORT.md.",
             fontsize=8.5, color=GRAY)

    out = ROOT / "results" / "plots" / "plain_summary.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

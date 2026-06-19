"""Phase 5 (timing) — measure and plot QGNN per-graph cost vs qubit count.

This is the honest version of "cost vs qubits": it directly times one
forward+backward of the QGNN on a representative graph at each node count present
in the dataset, which isolates the exponential statevector-simulation cost
(unlike a per-cell epoch time, which also depends on how many graphs are in the
training subset). Saves results/plots/qubit_cost_scaling.png.

Run:  python scripts/04_plot_qubit_scaling.py
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common.config import RESULTS_DIR  # noqa: E402
from common.data import load_processed  # noqa: E402
from models.quantum.qgnn import build_qgnn  # noqa: E402

PLOT_DIR = RESULTS_DIR / "plots"


def time_graph(model, g, reps: int = 5) -> float:
    model.zero_grad()
    model._graph_logit(g.x, g.edge_index).backward()  # warm (build device/tape)
    ts = []
    for _ in range(reps):
        model.zero_grad()
        t = time.perf_counter()
        out = model._graph_logit(g.x, g.edge_index)
        out.backward()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def main() -> int:
    graphs, manifest = load_processed()
    in_features = manifest["meta"]["n_features"]
    model = build_qgnn(in_features, n_layers=2, n_reupload=1)

    # One representative graph per distinct node (=qubit) count.
    by_n = {}
    for g in graphs:
        n = int(g.x.size(0))
        by_n.setdefault(n, g)
    ns = sorted(by_n)
    times_ms = [time_graph(model, by_n[n]) * 1000 for n in ns]

    print("per-graph fwd+bwd time (median):")
    for n, t in zip(ns, times_ms):
        print(f"  {n:2d} qubits: {t:8.1f} ms")

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ns, times_ms, marker="o", color="tab:green", label="measured (L2 QGNN)")
    ax.set_yscale("log")
    ax.set_xlabel("qubits = graph nodes")
    ax.set_ylabel("forward+backward time per graph, ms (log)")
    ax.set_title("QGNN simulation cost grows exponentially with qubits")

    # Reference: ideal 2x-per-qubit doubling anchored at the smallest point.
    ref = [times_ms[0] * (2.0 ** (n - ns[0])) for n in ns]
    ax.plot(ns, ref, linestyle="--", color="gray", alpha=0.7,
            label="2× per qubit (ideal statevector)")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    out = PLOT_DIR / "qubit_cost_scaling.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nWrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Micro-benchmark a single QGNN forward+backward to locate the bottleneck."""
from __future__ import annotations
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from common.data import load_processed
from models.quantum.qgnn import build_qgnn

graphs, manifest = load_processed()
in_features = manifest["meta"]["n_features"]
# pick a ~15-node graph
g = sorted(graphs, key=lambda d: d.x.size(0))[len(graphs)//2]
print(f"graph: n_nodes={g.x.size(0)}, n_edges~{g.edge_index.size(1)//2}, feat={in_features}")

m = build_qgnn(in_features, n_layers=2, n_reupload=1)
print(f"params={m.count_parameters()}")

# warm up (builds device + traces tape)
t=time.perf_counter(); out=m._graph_logit(g.x, g.edge_index); print(f"warm fwd: {time.perf_counter()-t:.3f}s")
t=time.perf_counter(); out.backward(); print(f"warm bwd: {time.perf_counter()-t:.3f}s")

# timed loop
import statistics
fwd, bwd = [], []
for _ in range(10):
    m.zero_grad()
    t=time.perf_counter(); out=m._graph_logit(g.x, g.edge_index); fwd.append(time.perf_counter()-t)
    t=time.perf_counter(); out.backward(); bwd.append(time.perf_counter()-t)
print(f"fwd mean={statistics.mean(fwd)*1000:.1f}ms  bwd mean={statistics.mean(bwd)*1000:.1f}ms")
print(f"=> per-graph fwd+bwd ~{(statistics.mean(fwd)+statistics.mean(bwd))*1000:.1f}ms")

# specs cost
t=time.perf_counter(); s=m.circuit_stats(g); print(f"circuit_stats: {time.perf_counter()-t:.3f}s -> {s}")

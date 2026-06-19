"""Estimate QGNN per-epoch and full-matrix runtime as a function of qubit cap,
by measuring per-graph fwd+bwd time vs qubit count and crossing it with MUTAG's
node-count distribution."""
from __future__ import annotations
import sys, time, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from torch_geometric.datasets import TUDataset
from models.quantum.qgnn import build_qgnn

raw = TUDataset(root=str(ROOT/"data"/"TUDataset"), name="MUTAG")
counts = np.array([int(g.num_nodes) for g in raw])
in_features = raw.num_node_features

# Measure per-graph fwd+bwd time at representative qubit counts.
m = build_qgnn(in_features, n_layers=2, n_reupload=1)
def time_one(g, reps=4):
    m._graph_logit(g.x, g.edge_index).backward(); m.zero_grad()  # warm
    ts=[]
    for _ in range(reps):
        m.zero_grad()
        t=time.perf_counter(); out=m._graph_logit(g.x, g.edge_index); out.backward()
        ts.append(time.perf_counter()-t)
    return statistics.median(ts)

MEASURE_CAP = 20   # never instantiate beyond this (memory guard; 28q OOMs)
by_size = {}
seen=set()
for g in raw:
    n=int(g.num_nodes)
    if n in seen or n > MEASURE_CAP: continue
    seen.add(n); by_size[n]=time_one(g)
print("per-graph fwd+bwd time by qubit count (s):")
for n in sorted(by_size): print(f"  {n:2d}q: {by_size[n]*1000:7.1f}ms")

# Extrapolate any missing size in range by nearest measured (cost ~ doubles/qubit).
_meas = max(by_size)
def t_of(n):
    if n in by_size: return by_size[n]
    if n > _meas: return by_size[_meas] * (2 ** (n - _meas))
    return by_size[min(by_size)]

def epoch_time(cap):
    kept = counts[counts<=cap]
    n_train = int(round(len(kept)*0.6*0.6/ (0.6)))  # approx; use 60% train of kept-ish
    # better: train fraction of survivors ~ 0.6*(kept after split). Use survivors*0.45 train + 0.4 eval
    survivors = kept
    # per-epoch: train graphs fwd+bwd + eval(val+test) fwd-only(~0.6x of fwd+bwd)
    times = np.array([t_of(int(n)) for n in survivors])
    n = len(survivors)
    n_tr = int(n*0.6); n_eval=int(n*0.4)
    # sample-free estimate: mean time * counts
    train_t = times.mean()*n_tr
    eval_t = times.mean()*0.55*n_eval
    return train_t+eval_t, n

print("\nEstimated QGNN cost by effective cap:")
print(f"{'cap':>4} {'survivors':>9} {'epoch_s':>8} {'cell(50ep)':>11} {'matrix_est':>11}")
# matrix: ~108 qgnn cells but subsets reduce cost; rough multiplier
for cap in [10,12,14,16,18,20]:
    et, n = epoch_time(cap)
    cell = et*50  # ~50 epochs to early stop, full-data cell
    # crude full-matrix: 9 qgnn variants*3 seeds=27 full-data-equiv cells + cheaper subsets (~1.6x)
    matrix = cell*27*1.6
    print(f"{cap:>4} {n:>9} {et:>8.1f} {cell:>11.0f} {matrix/3600:>9.1f}h")

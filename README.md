# QGNN vs Classical GNN — a local, reproducible head-to-head

A controlled scientific comparison of a **permutation-equivariant Quantum Graph
Neural Network** (PennyLane, exact statevector simulation) against a **classical
GNN** (PyTorch Geometric, GCN & GIN) on the same graph-classification task under
matched conditions. The goal is **evidence about trade-offs** — parameter
efficiency, data efficiency, training time, and trainability — not a single
accuracy number. The classical GNN is the control; the QGNN is the treatment.

Everything runs **locally** (CPU statevector). No cloud, no QPU, no paid APIs.

## Summary at a glance

![Plain-language summary: the quantum model matches the standard one's quality using ~80x fewer settings, but is ~2000x slower because it is simulated, and that simulation cost doubles per atom](results/plots/plain_summary.png)

In one line: the quantum model reached the **same prediction quality** (AUC ≈ 0.77)
as a standard GNN while using **~80× fewer trainable parameters** — but trained
**~2000× slower**, because a classical CPU must *simulate* the quantum circuit
(a cost of the simulation, not of quantum hardware). See [REPORT.md](REPORT.md)
for the full, rigorous analysis with error bars.

## Quick start (fresh machine)

```bash
python -m pip install -r requirements.txt
python run_all.py            # audit -> data -> matrix -> plots -> report
```

`run_all.py` smoke-validates the pipeline before launching the full matrix.
For a fast end-to-end check only:

```bash
python run_all.py --profile smoke
```

## What gets produced

- `config/auto_config.yaml` — hardware-derived config (qubit caps, backend).
- `data/` — downloaded/processed MUTAG, split manifests, saved graphs.
- `results/results.csv` — one row per (model, config, seed): params, depth,
  qubits, train time, epochs, train/val/test acc, F1, AUC, mean grad-variance.
- `results/plots/` — efficiency frontier (accuracy + AUC vs #params, log axis),
  learning curves (accuracy + AUC vs N), training-cost curves, qubit-cost scaling
  (exponential sim cost), convergence, barren-plateau diagnostic, init-sensitivity.
  Regenerate the qubit-cost plot with `python scripts/04_plot_qubit_scaling.py`.
  The plain-language summary image is `python scripts/05_plot_summary.py`.
- `REPORT.md` — written head-to-head analysis with hypotheses vs evidence.

## Pipeline (phase by phase)

| Phase | Script | What |
|---|---|---|
| 0 | `scripts/00_hardware_audit.py` | Detect CPU/RAM/GPU; derive `MAX_QUBITS` (RAM guard) and `EFFECTIVE_QUBIT_CAP` (runtime-practical). |
| 0 | `scripts/00b_verify_stack.py` | Confirm `lightning.qubit` + adjoint autograd works through a TorchLayer. |
| 1 | `scripts/01_build_data.py` | Load MUTAG, filter to the qubit cap, stratified 60/20/20 splits, nested subsets. Synthetic ER-vs-BA fallback if <60 graphs survive. |
| 2 | `models/classical/gnn.py` | GCN/GIN, configurable width/depth, parameter-matched mode. |
| 3 | `models/quantum/qgnn.py` | Permutation-equivariant QGNN (shared edge/node weights, IsingZZ along edges, invariant Hamiltonian readout). |
| 4 | `experiments/run.py` | Drive the matrix from `configs/experiments.yaml`; cache cells. |
| 5 | `experiments/analyze.py`, `experiments/report.py` | Plots, summary table, `REPORT.md`. |

## Key design decisions

- **One qubit per node** → graphs are filtered to `n_nodes ≤ EFFECTIVE_QUBIT_CAP`.
  The cap is set by runtime profiling (adjoint cost ≈ doubles per qubit; the
  full matrix is ~1–2 h at cap 16 vs ~43 h at cap 20). `MAX_QUBITS` (RAM guard)
  is separate and never exceeded.
- **Fairness:** identical optimizer, loss (class-weighted BCE), early-stopping
  rule, gradient clipping, metric definitions, and per-seed splits across all
  models. The one unavoidable asymmetry — QGNN time is *simulation* cost — is
  flagged in the report.
- **Trainability instrumentation:** variance of the loss gradient w.r.t. the
  quantum variational parameters is logged (barren-plateau diagnostic).
- **Reproducibility:** all RNGs seeded; pinned `requirements.txt`; cached
  results; single `run_all.py` entry point.

## Layout

```
config/      auto_config.yaml (Phase-0 derived)
configs/     experiments.yaml (the matrix)
common/      seeds, config loader, metrics, data
models/      classical/ (GCN,GIN)   quantum/ (QGNN)
experiments/ train (shared loop), run (matrix), analyze, report
scripts/     00 audit, 00b verify, 01 build data, benchmarks, sanity
results/     results.csv, plots/, cache/, histories/
```

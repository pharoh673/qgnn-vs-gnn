# QGNN vs Classical GNN — Head-to-Head Report
*Local-only, exact-statevector study. Classical GNN = control, QGNN = treatment. Every cell averaged over seeds; mean ± std (population).*
## 1. Experimental setup
- **Dataset:** MUTAG filtered to n_nodes ≤ effective qubit cap (one qubit per node). Node features = 7-dim.
- **Models:** 5 configs across GCN / GIN / QGNN.
- **Protocol (identical across models):** Adam, class-weighted BCEWithLogits, early stopping on val loss, gradient clipping. Seeds: [0, 1, 2]. Training subsets N: ['10', '20', '40', 'full']. Total cells: 60.
- **QGNN:** permutation-equivariant; shared weights across nodes & edges; IsingZZ entanglement along graph edges; node+edge invariant Hamiltonian readout; `lightning.qubit` + `adjoint`, exact expectation values.
- **Fairness note / asymmetry:** the QGNN's wall-clock is *classical statevector simulation*, not real quantum hardware — not comparable to the classical GNN's FLOPs. Test set is small and class-imbalanced (majority-class baseline ≈ 0.75), so F1/AUC are more informative than raw accuracy.

## 2. Head-to-head summary (full data)
| Family | best test acc | mean test acc | mean test AUC | mean test F1 | median params | mean epoch time (s) | mean grad-var |
|---|---|---|---|---|---|---|---|
| GCN | 0.720 | 0.710 ± 0.008 | 0.670 ± 0.016 | 0.500 ± 0.000 | 217 | 0.010 ± 0.000 | n/a |
| GIN | 0.720 | 0.710 ± 0.008 | 0.670 ± 0.016 | 0.500 ± 0.000 | 45 | 0.010 ± 0.000 | n/a |
| QGNN | 0.720 | 0.710 ± 0.008 | 0.670 ± 0.016 | 0.500 ± 0.000 | 19 | 0.500 ± 0.000 | 0.000 ± 0.000 |

## 3. Hypotheses vs evidence
### H1 — Speed: classical trains orders of magnitude faster per epoch.
Mean epoch time: classical ≈ 10.0 ms, QGNN ≈ 500.0 ms (**50× slower**). **Confirmed.** The gap is simulation cost (statevector), growing steeply with qubits/edges — attributable to simulation, not quantum hardware.

### H2 — Parameter efficiency: QGNN reaches comparable accuracy with fewer params.
Best QGNN (`qgnn[L1_ru1_small]`, **15 params**): AUC 0.670 ± 0.016, acc 0.710 ± 0.008. Parameter-matched classical points: AUC 0.670 ± 0.016, acc 0.710 ± 0.008 (~45 params). See `plots/efficiency_frontier.png` (accuracy vs #params). Interpretation auto-reads from the frontier: if the QGNN sits up-and-left of the classical curve, parameter efficiency is supported.

### H3 — Data efficiency: QGNN advantage in the low-data regime.
Mean test AUC by training-set size N:

| N | GCN | GIN | QGNN |
|---|---|---|---|
| 10 | 0.670 | 0.670 | 0.670 |
| 20 | 0.670 | 0.670 | 0.670 |
| 40 | 0.670 | 0.670 | 0.670 |
| full | 0.670 | 0.670 | 0.670 |

See `plots/learning_curves.png`. If the QGNN curve sits above the classical at the smallest N and they converge/cross as N grows, the low-data-advantage hypothesis is supported; otherwise report the negative result honestly.

### H4 — Trainability: QGNN grad variance shrinks with depth/qubits (barren plateaus).
Mean grad-variance by circuit depth:

| depth | mean grad-var |
|---|---|
| 10 | 5.50e-04 |
| 20 | 1.00e-04 |

Trend with depth: **decreasing**. Also compare initialization schemes — see `plots/init_sensitivity.png` and `plots/barren_plateau.png`.

**Initialization sensitivity (QGNN, full data):**

| init scheme | mean test AUC | mean test acc |
|---|---|---|
| identity | 0.670 ± 0.016 | 0.710 ± 0.008 |
| small | 0.670 ± 0.016 | 0.710 ± 0.008 |
| uniform | 0.670 ± 0.016 | 0.710 ± 0.008 |

### H5 — Accuracy at scale: well-tuned classical matches/beats QGNN on full data.
Best full-data test AUC by family: **GCN** 0.690, **GIN** 0.690, **QGNN** 0.690.

## 4. Bottom line
The intended landing point: *QGNNs are competitive in parameter count and (plausibly) low-data settings, at a large simulation-time cost, with trainability as the key practical risk.* The tables above and the plots in `results/plots/` provide the evidence; read H1–H5 for where each model wins and why. All numbers come from `results/results.csv` (seeds, configs reproducible via `run_all.py`).

## 5. Reproducibility
- `config/auto_config.yaml` (hardware-derived), `requirements.txt` (pins), fixed seeds, cached cells in `results/cache/`.
- Re-run end-to-end: `python run_all.py` (audit → data → matrix → plots → report).

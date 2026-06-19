"""Shared metric definitions — identical across models for fair comparison.

Binary classification from a single logit per graph. We compute accuracy, F1
(binary, positive class = 1), and ROC-AUC from probabilities. Metric definitions
are centralized here precisely so classical and quantum runs cannot drift.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def binary_metrics(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """logits: (N,) raw scores; labels: (N,) in {0,1}. Returns acc/f1/auc."""
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(np.int64)

    acc = float(accuracy_score(labels, preds))
    # F1 / AUC undefined for single-class batches; guard with safe fallbacks.
    f1 = float(f1_score(labels, preds, zero_division=0))
    if len(np.unique(labels)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(labels, probs))
    return {"acc": acc, "f1": f1, "auc": auc}

"""Shared training / evaluation loop — identical protocol for every model.

Fairness: classical and quantum models go through THIS code path with the same
optimizer family (Adam), loss (BCEWithLogits), early-stopping rule, gradient
clipping, and metric definitions. Any asymmetry would show up here, so there is
exactly one implementation.

Also instruments QGNN trainability: if a model exposes quantum_parameters(), we
log the variance of the loss gradient w.r.t. those parameters (barren-plateau
diagnostic).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn

from common.metrics import binary_metrics


@dataclass
class TrainConfig:
    lr: float = 0.01
    weight_decay: float = 0.0
    max_epochs: int = 100
    patience: int = 20            # early stop on val loss
    grad_clip: float = 1.0
    target_acc: float = 0.8       # for time-to-target-accuracy
    class_weighted: bool = True   # pos_weight from train balance (same for all models)
    log_grad_var: bool = True
    verbose: bool = False


@dataclass
class RunHistory:
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)
    epoch_time: List[float] = field(default_factory=list)
    grad_var: List[float] = field(default_factory=list)
    cum_time: List[float] = field(default_factory=list)


def _grad_variance(params: List[nn.Parameter]) -> Optional[float]:
    grads = [p.grad.detach().reshape(-1) for p in params if p.grad is not None]
    if not grads:
        return None
    flat = torch.cat(grads)
    if flat.numel() < 2:
        return float(flat.pow(2).mean().item())  # single param: use magnitude^2
    return float(flat.var(unbiased=False).item())


@torch.no_grad()
def evaluate(model, loader, loss_fn, device) -> Dict[str, float]:
    model.eval()
    all_logits, all_labels, losses = [], [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        y = batch.y.float().view(-1)
        losses.append(loss_fn(logits, y).item() * y.size(0))
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(y.detach().cpu().numpy())
    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    n = len(labels)
    m = binary_metrics(logits, labels)
    m["loss"] = float(np.sum(losses) / max(n, 1))
    return m


def train_model(model, train_loader, val_loader, test_loader,
                cfg: TrainConfig, device="cpu") -> dict:
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Class-weighted BCE to counter the post-filter MUTAG imbalance (~75/25).
    # Identical for both models (computed from the same train split) -> fair.
    pos_weight = None
    if cfg.class_weighted:
        ys = []
        for batch in train_loader:
            ys.append(batch.y.float().view(-1))
        y_all = torch.cat(ys)
        n_pos = float(y_all.sum().item())
        n_neg = float(y_all.numel() - n_pos)
        if n_pos > 0:
            pos_weight = torch.tensor([n_neg / n_pos], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    quantum_params = (model.quantum_parameters()
                      if hasattr(model, "quantum_parameters") else [])

    history = RunHistory()
    best_val_loss = float("inf")
    best_state = None
    best_epoch = -1
    epochs_no_improve = 0
    time_to_target = None
    t0 = time.perf_counter()

    for epoch in range(cfg.max_epochs):
        model.train()
        epoch_start = time.perf_counter()
        running, n_seen, grad_vars = 0.0, 0, []

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            y = batch.y.float().view(-1)
            loss = loss_fn(logits, y)
            loss.backward()
            if cfg.log_grad_var and quantum_params:
                gv = _grad_variance(quantum_params)
                if gv is not None:
                    grad_vars.append(gv)
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            running += loss.item() * y.size(0)
            n_seen += y.size(0)

        epoch_time = time.perf_counter() - epoch_start
        train_loss = running / max(n_seen, 1)
        val = evaluate(model, val_loader, loss_fn, device)

        history.train_loss.append(train_loss)
        history.val_loss.append(val["loss"])
        history.val_acc.append(val["acc"])
        history.epoch_time.append(epoch_time)
        history.grad_var.append(float(np.mean(grad_vars)) if grad_vars else float("nan"))
        history.cum_time.append(time.perf_counter() - t0)

        if time_to_target is None and val["acc"] >= cfg.target_acc:
            time_to_target = history.cum_time[-1]

        if cfg.verbose:
            print(f"  epoch {epoch:3d} | train {train_loss:.4f} | "
                  f"val_loss {val['loss']:.4f} | val_acc {val['acc']:.3f} | "
                  f"{epoch_time:.2f}s")

        # Early stopping on val loss.
        if val["loss"] < best_val_loss - 1e-5:
            best_val_loss = val["loss"]
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    total_time = time.perf_counter() - t0
    train_metrics = evaluate(model, train_loader, loss_fn, device)
    val_metrics = evaluate(model, val_loader, loss_fn, device)
    test_metrics = evaluate(model, test_loader, loss_fn, device)

    valid_gv = [g for g in history.grad_var if not np.isnan(g)]
    return {
        "params": model.count_parameters(),
        "epochs_run": len(history.train_loss),
        "best_epoch": best_epoch,
        "total_train_time_s": total_time,
        "mean_epoch_time_s": float(np.mean(history.epoch_time)) if history.epoch_time else float("nan"),
        "time_to_target_s": time_to_target,
        "target_acc": cfg.target_acc,
        "train_acc": train_metrics["acc"],
        "val_acc": val_metrics["acc"],
        "test_acc": test_metrics["acc"],
        "test_f1": test_metrics["f1"],
        "test_auc": test_metrics["auc"],
        "mean_grad_var": float(np.mean(valid_gv)) if valid_gv else float("nan"),
        "history": history.__dict__,
    }

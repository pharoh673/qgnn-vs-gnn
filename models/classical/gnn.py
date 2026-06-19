"""Phase 2 — classical GNN baseline (the control).

Two selectable message-passing variants:
  * GCN  — Kipf & Welling graph convolution.
  * GIN  — Graph Isomorphism Network (stronger structural baseline).

Architecture: n_layers message-passing blocks -> global pool (mean or sum) ->
MLP head -> single logit. Configurable n_layers / hidden_dim so we can run each
model at several parameter counts, including a "parameter-matched" point sized to
the QGNN (see fit_hidden_dim_for_params).

All models expose forward(batch) -> logits of shape (B,) and a count_parameters()
helper, matching the QGNN interface so the training loop is shared.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, GINConv, global_add_pool, global_mean_pool


def _mlp(in_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
    )


class ClassicalGNN(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 32,
        n_layers: int = 2,
        conv: Literal["gcn", "gin"] = "gin",
        pool: Literal["mean", "sum"] = "mean",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv_type = conv
        self.pool = global_mean_pool if pool == "mean" else global_add_pool
        self.dropout = dropout

        self.convs = nn.ModuleList()
        dims = [in_features] + [hidden_dim] * n_layers
        for i in range(n_layers):
            if conv == "gcn":
                self.convs.append(GCNConv(dims[i], dims[i + 1]))
            elif conv == "gin":
                self.convs.append(GINConv(_mlp(dims[i], dims[i + 1]), train_eps=True))
            else:
                raise ValueError(f"unknown conv '{conv}'")

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = x.float()
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            if self.dropout:
                x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.pool(x, batch)
        return self.head(x).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_classical(in_features: int, **kwargs) -> ClassicalGNN:
    return ClassicalGNN(in_features=in_features, **kwargs)


def fit_hidden_dim_for_params(
    in_features: int, target_params: int, conv: str = "gin",
    n_layers: int = 2, lo: int = 2, hi: int = 256,
) -> int:
    """Smallest hidden_dim whose param count is >= target (parameter-matched mode).

    Sweeps hidden_dim and returns the width whose total trainable parameters are
    closest to target_params, so the classical control can be sized to the QGNN.
    """
    best_h, best_gap = lo, None
    for h in range(lo, hi + 1):
        m = ClassicalGNN(in_features, hidden_dim=h, n_layers=n_layers, conv=conv)
        gap = abs(m.count_parameters() - target_params)
        if best_gap is None or gap < best_gap:
            best_gap, best_h = gap, h
    return best_h

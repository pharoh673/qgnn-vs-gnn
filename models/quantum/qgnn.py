"""Phase 3 — permutation-equivariant Quantum GNN.

Design (every structural choice configurable):

* Qubit<->node mapping: one qubit per graph node. Graphs are filtered to
  n_nodes <= EFFECTIVE_QUBIT_CAP so each graph fits, and a graph uses ONLY as
  many qubits as it has nodes (small graphs stay cheap to simulate).

* Node feature encoding: a SHARED trainable linear map (features -> 1 angle per
  node) feeds RY angle encoding on each qubit. Data re-uploading re-applies this
  encoding before the first `n_reupload` variational layers.

* Graph-structured entanglement: each variational layer applies IsingZZ ONLY
  along the edges of that graph's adjacency, with a SINGLE shared parameter per
  layer used on every edge. Sharing one weight across all edges (and one set of
  single-qubit angles across all nodes) is what makes the circuit permutation
  EQUIVARIANT — the quantum analogue of GNN message passing with shared weights.
  Because weights are shared, the trainable-parameter count is independent of
  graph size.

* Variational layers: n_layers x (edge IsingZZ block + shared single-qubit
  RX/RY/RZ rotations on every qubit).

* Readout: two permutation-INVARIANT Hamiltonian observables measured directly,
  a node term  H_node = (1/n) sum_i Z_i  and an edge term
  H_edge = (1/|E|) sum_{(i,j) in E} Z_i Z_j -> tiny classical linear head (2->1)
  -> single logit. Measuring two summed Hamiltonians instead of n per-qubit <Z>
  is BOTH the invariant pooling (mirrors a classical global pool over nodes and
  edges) AND a ~5x speedup: adjoint differentiation cost scales with the number
  of observables, so 2 observables << n observables. (A naive per-qubit readout
  costs O(n) adjoint sweeps per graph.)

* Gradients: PennyLane torch interface + diff_method="adjoint" (exact, fast).

NOTE ON TorchLayer: qml.qnn.TorchLayer assumes a fixed wire count, which is
incompatible with variable graph sizes. We instead manage the shared torch
Parameters ourselves and call per-size QNodes through the torch interface, which
gives the same end-to-end PyTorch autograd. This is a deliberate, documented
deviation required by variable n_qubits.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pennylane as qml
import torch
from torch import nn

N_LAYER_PARAMS = 4  # per layer: [gamma_ZZ, rx, ry, rz]


def _unique_edges(edge_index: torch.Tensor) -> Tuple[Tuple[int, int], ...]:
    """Undirected unique edges (i<j), self-loops removed."""
    seen = set()
    ei = edge_index.cpu().numpy()
    for k in range(ei.shape[1]):
        i, j = int(ei[0, k]), int(ei[1, k])
        if i == j:
            continue
        a, b = (i, j) if i < j else (j, i)
        seen.add((a, b))
    return tuple(sorted(seen))


class QGNN(nn.Module):
    def __init__(
        self,
        in_features: int,
        n_layers: int = 2,
        n_reupload: int = 1,
        backend: str = "lightning.qubit",
        diff_method: str = "adjoint",
        init_scheme: str = "small",   # 'small' | 'uniform' | 'identity'
        init_seed: int = 0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.n_layers = n_layers
        self.n_reupload = min(n_reupload, n_layers)
        self.backend = backend
        self.diff_method = diff_method
        self.init_scheme = init_scheme

        # Shared trainable encoder: features -> 1 angle per node.
        self.encoder = nn.Linear(in_features, 1)
        # Shared variational weights (graph-size independent) -> permutation equivariance.
        self.var_weights = nn.Parameter(torch.empty(n_layers, N_LAYER_PARAMS))
        # Tiny invariant readout head: [mean<Z>, mean<Z^2>] -> logit.
        self.head = nn.Linear(2, 1)

        self._init_parameters(init_scheme, init_seed)

        # Cache one QNode (and its device) per distinct qubit count.
        self._qnodes: Dict[int, callable] = {}

    # ------------------------------------------------------------------ init
    def _init_parameters(self, scheme: str, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            # Encoder + head: modest random init regardless of scheme.
            nn.init.normal_(self.encoder.weight, std=0.5, generator=g)
            nn.init.zeros_(self.encoder.bias)
            nn.init.normal_(self.head.weight, std=0.5, generator=g)
            nn.init.zeros_(self.head.bias)

            if scheme == "small":          # near-identity, small random
                self.var_weights.copy_(0.1 * torch.randn(
                    self.var_weights.shape, generator=g))
            elif scheme == "uniform":      # uniform [0, 2pi]
                self.var_weights.copy_(2 * np.pi * torch.rand(
                    self.var_weights.shape, generator=g))
            elif scheme == "identity":     # structured: identity block (zeros)
                self.var_weights.zero_()
            else:
                raise ValueError(f"unknown init_scheme '{scheme}'")

    # -------------------------------------------------------------- circuit
    def _get_qnode(self, n_qubits: int):
        if n_qubits in self._qnodes:
            return self._qnodes[n_qubits]

        dev = qml.device(self.backend, wires=n_qubits)
        n_layers, n_reupload = self.n_layers, self.n_reupload

        @qml.qnode(dev, interface="torch", diff_method=self.diff_method)
        def circuit(angles, weights, edges):
            # Initial angle encoding.
            for i in range(n_qubits):
                qml.RY(angles[i], wires=i)
            for layer in range(n_layers):
                if layer < n_reupload:               # data re-uploading
                    for i in range(n_qubits):
                        qml.RY(angles[i], wires=i)
                g = weights[layer]
                for (i, j) in edges:                  # edge-structured entanglement
                    qml.IsingZZ(g[0], wires=[i, j])   # shared gamma across edges
                for i in range(n_qubits):             # shared single-qubit rotations
                    qml.RX(g[1], wires=i)
                    qml.RY(g[2], wires=i)
                    qml.RZ(g[3], wires=i)
            # Permutation-invariant readout: node-mean and edge-mean Z observables.
            node_H = qml.Hamiltonian(
                [1.0 / n_qubits] * n_qubits,
                [qml.PauliZ(i) for i in range(n_qubits)])
            if edges:
                edge_H = qml.Hamiltonian(
                    [1.0 / len(edges)] * len(edges),
                    [qml.PauliZ(i) @ qml.PauliZ(j) for (i, j) in edges])
            else:  # edgeless graph: edge readout is identically 0
                edge_H = qml.Hamiltonian([0.0], [qml.Identity(0)])
            return [qml.expval(node_H), qml.expval(edge_H)]

        self._qnodes[n_qubits] = circuit
        return circuit

    def _graph_logit(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n_qubits = x.size(0)
        angles = self.encoder(x.float()).squeeze(-1)   # (n_qubits,), differentiable
        edges = _unique_edges(edge_index)
        circuit = self._get_qnode(n_qubits)
        out = circuit(angles, self.var_weights, edges)
        feat = torch.stack(list(out)).to(torch.float32)   # [node_mean, edge_mean]
        return self.head(feat).squeeze(-1)

    def forward(self, data) -> torch.Tensor:
        """data: a PyG Batch. Returns logits of shape (B,)."""
        graphs = data.to_data_list()
        logits = [self._graph_logit(g.x, g.edge_index) for g in graphs]
        return torch.stack(logits)

    # --------------------------------------------------------------- helpers
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def quantum_parameters(self) -> List[nn.Parameter]:
        """Variational quantum weights — the params for barren-plateau analysis."""
        return [self.var_weights]

    def circuit_stats(self, example_graph) -> dict:
        """Depth / two-qubit-gate count / qubit count for one graph."""
        n_qubits = int(example_graph.x.size(0))
        edges = _unique_edges(example_graph.edge_index)
        circuit = self._get_qnode(n_qubits)
        angles = self.encoder(example_graph.x.float()).squeeze(-1).detach()
        specs = qml.specs(circuit)(angles, self.var_weights.detach(), edges)
        res = specs.get("resources", specs)
        depth = getattr(res, "depth", None)
        gate_types = getattr(res, "gate_types", {})
        two_qubit = int(gate_types.get("IsingZZ", len(edges) * self.n_layers))
        return {
            "n_qubits": n_qubits,
            "n_edges": len(edges),
            "circuit_depth": int(depth) if depth is not None else None,
            "two_qubit_gates": two_qubit,
        }


def build_qgnn(in_features: int, **kwargs) -> QGNN:
    return QGNN(in_features=in_features, **kwargs)

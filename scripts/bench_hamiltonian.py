"""Benchmark the redesigned readout: 2 invariant Hamiltonian observables vs the
old 16 per-qubit expvals, lightning adjoint + torch."""
from __future__ import annotations
import sys, time, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch, pennylane as qml

n_qubits, n_layers = 16, 2
edges = tuple((i, (i+1) % n_qubits) for i in range(n_qubits)) + ((0,5),(3,9))

def ansatz(angles, weights):
    for i in range(n_qubits):
        qml.RY(angles[i], wires=i)
    for layer in range(n_layers):
        if layer == 0:
            for i in range(n_qubits):
                qml.RY(angles[i], wires=i)
        g = weights[layer]
        for (i, j) in edges:
            qml.IsingZZ(g[0], wires=[i, j])
        for i in range(n_qubits):
            qml.RX(g[1], wires=i); qml.RY(g[2], wires=i); qml.RZ(g[3], wires=i)

dev = qml.device("lightning.qubit", wires=n_qubits)

def make(kind):
    @qml.qnode(dev, interface="torch", diff_method="adjoint")
    def qn(angles, weights):
        ansatz(angles, weights)
        if kind == "per_qubit":
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        # 2 invariant Hamiltonians: node mean, edge mean
        node_H = qml.Hamiltonian([1.0/n_qubits]*n_qubits,
                                 [qml.PauliZ(i) for i in range(n_qubits)])
        edge_H = qml.Hamiltonian([1.0/len(edges)]*len(edges),
                                 [qml.PauliZ(i) @ qml.PauliZ(j) for (i, j) in edges])
        return [qml.expval(node_H), qml.expval(edge_H)]
    return qn

for kind in ("per_qubit", "two_hamiltonians"):
    qn = make(kind)
    a = torch.randn(n_qubits, dtype=torch.float64, requires_grad=True)
    w = torch.randn(n_layers, 4, dtype=torch.float64, requires_grad=True)
    out = qn(a, w); torch.stack(list(out)).sum().backward()  # warm
    ts = []
    for _ in range(10):
        a.grad=None; w.grad=None
        t=time.perf_counter()
        out = qn(a, w); torch.stack(list(out)).sum().backward()
        ts.append(time.perf_counter()-t)
    print(f"{kind:18s} fwd+bwd mean={statistics.mean(ts)*1000:7.1f}ms  (n_obs={2 if kind!='per_qubit' else n_qubits})")

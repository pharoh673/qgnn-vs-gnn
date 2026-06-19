"""Verify the numpy/autograd-interface adjoint VALUE+JACOBIAN is fast, so a custom
torch.autograd.Function bridge will be cheap end-to-end."""
from __future__ import annotations
import sys, time, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pennylane as qml
from pennylane import numpy as pnp

n_qubits, n_layers = 16, 2
edges = tuple((i, (i+1) % n_qubits) for i in range(n_qubits)) + ((0,5),(3,9))

dev = qml.device("lightning.qubit", wires=n_qubits)

def circuit_fn(angles, weights):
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
    return qml.math.stack([qml.expval(qml.PauliZ(i)) for i in range(n_qubits)])

qn = qml.QNode(circuit_fn, dev, interface="autograd", diff_method="adjoint")
angles = pnp.array(pnp.random.randn(n_qubits), requires_grad=True)
w = pnp.array(pnp.random.randn(n_layers, 4), requires_grad=True)

qn(angles, w)  # warm
tv = []
for _ in range(10):
    t = time.perf_counter(); qn(angles, w); tv.append(time.perf_counter()-t)
print(f"value           mean={statistics.mean(tv)*1000:7.1f}ms")

jac = qml.jacobian(lambda a, ww: qml.math.sum(qn(a, ww)))
jac(angles, w)  # warm
tj = []
for _ in range(10):
    t = time.perf_counter(); jac(angles, w); tj.append(time.perf_counter()-t)
print(f"value+grad(sum) mean={statistics.mean(tj)*1000:7.1f}ms")

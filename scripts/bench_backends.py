"""Compare backend/interface/diff_method combinations for the QGNN circuit to
locate the forward-pass overhead."""
from __future__ import annotations
import sys, time, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch, pennylane as qml

n_qubits = 16
n_layers = 2
edges = tuple((i, (i+1) % n_qubits) for i in range(n_qubits)) + ((0,5),(3,9))
angles_np = np.random.randn(n_qubits)
w_np = np.random.randn(n_layers, 4)

def circuit_fn(angles, weights, edges):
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
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

def bench(label, dev_name, interface, diff, use_torch, reps=10):
    dev = qml.device(dev_name, wires=n_qubits)
    qn = qml.QNode(circuit_fn, dev, interface=interface, diff_method=diff)
    if use_torch:
        a = torch.tensor(angles_np, requires_grad=True)
        w = torch.tensor(w_np, requires_grad=True)
    else:
        a, w = angles_np, w_np
    # warm
    out = qn(a, w, edges)
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        out = qn(a, w, edges)
        if use_torch:
            torch.stack(list(out)).sum()  # realize
        times.append(time.perf_counter()-t)
    print(f"{label:48s} fwd mean={statistics.mean(times)*1000:7.1f}ms")

bench("lightning.qubit + torch + adjoint", "lightning.qubit", "torch", "adjoint", True)
bench("lightning.qubit + torch + parameter-shift", "lightning.qubit", "torch", "parameter-shift", True)
bench("lightning.qubit + numpy + adjoint", "lightning.qubit", "autograd", "adjoint", False)
bench("default.qubit + torch + backprop", "default.qubit", "torch", "backprop", True)
bench("default.qubit + numpy + None(fwd only)", "default.qubit", None, None, False)

# raw tape construction cost (no execution)
t = time.perf_counter()
for _ in range(10):
    with qml.tape.QuantumTape() as tape:
        circuit_fn(angles_np, w_np, edges)
print(f"{'raw tape construction only':48s}      ={ (time.perf_counter()-t)/10*1000:7.1f}ms")

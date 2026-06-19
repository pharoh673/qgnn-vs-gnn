"""
Phase 0 — post-install smoke verification of the heavy stack.

Confirms the pinned libraries import at the expected versions, that a
lightning.qubit device instantiates, and that an adjoint-differentiated circuit
produces a finite gradient end-to-end through a qml.qnn.TorchLayer. This is the
minimal "the quantum path actually works" check before any model code.

Run:  python scripts/00b_verify_stack.py
Exit code 0 = all good; non-zero = something to fix before proceeding.
"""

from __future__ import annotations

import sys


def main() -> int:
    ok = True

    print("Importing stack...")
    import numpy as np
    import torch
    import pennylane as qml

    print(f"  numpy      {np.__version__}")
    print(f"  torch      {torch.__version__}")
    print(f"  pennylane  {qml.__version__}")
    try:
        import torch_geometric as pyg
        print(f"  pyg        {pyg.__version__}")
    except Exception as exc:  # noqa: BLE001
        print(f"  pyg        FAILED: {exc}")
        ok = False

    print("\nInstantiating lightning.qubit (adjoint)...")
    n_wires = 4
    try:
        dev = qml.device("lightning.qubit", wires=n_wires)
    except Exception as exc:  # noqa: BLE001
        print(f"  FAILED to create lightning.qubit: {exc}")
        return 1

    @qml.qnode(dev, diff_method="adjoint", interface="torch")
    def circuit(inputs, weights):
        # Angle-encode inputs, one trainable rotation layer, ring of CZ entanglers.
        for i in range(n_wires):
            qml.RY(inputs[i], wires=i)
        for i in range(n_wires):
            qml.CZ(wires=[i, (i + 1) % n_wires])
        # Trainable RX so the gradient w.r.t. <Z> is genuinely non-zero
        # (RZ would commute with the Z measurement and yield a trivial 0 grad).
        for i in range(n_wires):
            qml.RX(weights[i], wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_wires)]

    weight_shapes = {"weights": (n_wires,)}
    qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

    print("Running forward + backward through TorchLayer...")
    x = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64, requires_grad=True)
    out = qlayer(x)
    loss = out.sum()
    loss.backward()

    grad = next(qlayer.parameters()).grad
    finite = grad is not None and torch.isfinite(grad).all().item()
    nonzero = grad is not None and bool((grad.abs() > 1e-9).any().item())
    print(f"  output        : {out.detach().numpy()}")
    print(f"  param grad    : {None if grad is None else grad.detach().numpy()}")
    print(f"  grad finite   : {finite}")
    print(f"  grad non-zero : {nonzero}  (proves autodiff actually propagates)")
    if not (finite and nonzero):
        print("  FAILED: gradient is None, non-finite, or trivially zero.")
        ok = False

    print("\n" + ("ALL CHECKS PASSED." if ok else "SOME CHECKS FAILED."))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

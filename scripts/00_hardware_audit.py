"""
Phase 0 — Environment & Hardware Audit.

Detects CPU / RAM / GPU / disk, reports library versions, then derives a
hardware-safe configuration (MAX_QUBITS, simulator backend, diff_method,
batch_size, n_jobs) and writes it to config/auto_config.yaml.

Gating rule: a statevector of n qubits in complex128 needs 2**n * 16 bytes.
Backprop / parameter-shift inflate live memory ~3-5x, so we size MAX_QUBITS so
that (statevector * SAFETY_MULTIPLIER) stays under 25% of *available* RAM.

This script imports the heavy stack (torch / pennylane) defensively: missing
libraries are reported, not fatal, so the audit can run on a fresh machine
before `pip install -r requirements.txt`.

Run:  python scripts/00_hardware_audit.py
"""

from __future__ import annotations

import importlib
import math
import os
import platform
import shutil
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# Tunable safety constants (documented so the cap is auditable).
# ----------------------------------------------------------------------------
BYTES_PER_AMPLITUDE = 16          # complex128 = 2 * float64
SAFETY_MULTIPLIER = 5.0           # autodiff live-memory inflation (3-5x); use 5x
RAM_FRACTION_CAP = 0.25           # state+overhead must stay under 25% of avail RAM
GPU_QUBIT_THRESHOLD = 18          # below this, GPU launch overhead dominates
MIN_USEFUL_QUBITS = 8             # below this the QGNN<->GNN comparison is moot

# Runtime-practical cap that graphs are actually filtered to. The RAM-derived
# MAX_QUBITS is only a *memory* guard; adjoint-diff sim time roughly doubles per
# qubit, so we filter graphs to this smaller cap for tractable wall-clock. Set
# from the Phase-0 decision; clamped to MAX_QUBITS so it can never exceed memory.
# Profiling: per-graph adjoint cost explodes past 16q (16q=82ms, 18q=519ms,
# 20q=3.8s). Cap=18 keeps MUTAG (98 graphs > 60 threshold) for a bigger, more
# balanced test set; the cost is offset by cell-level process parallelism in
# experiments/run.py (--jobs), which runs the independent matrix cells across all
# cores. Single-threaded the cap-18 matrix is ~4h; parallel it is ~30-45min.
EFFECTIVE_QUBIT_CAP = 18

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "auto_config.yaml"


def _hr(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _try_version(module_name: str) -> str:
    """Return a module's version, preferring installed package metadata.

    Some packages (e.g. pennylane_lightning) do not expose __version__ on the
    importable module, so fall back to importlib.metadata by distribution name.
    """
    # Map import name -> distribution name where they differ.
    dist_names = {
        "pennylane_lightning": "pennylane-lightning",
        "sklearn": "scikit-learn",
        "yaml": "PyYAML",
    }
    try:
        mod = importlib.import_module(module_name)
        v = getattr(mod, "__version__", None)
        if v:
            return v
    except Exception as exc:  # noqa: BLE001 - we want to report any failure
        return f"NOT INSTALLED ({type(exc).__name__})"
    # Module imported but no __version__ — try package metadata.
    try:
        from importlib.metadata import version as _pkg_version

        return _pkg_version(dist_names.get(module_name, module_name))
    except Exception:  # noqa: BLE001
        return "unknown"


def detect_cpu() -> dict:
    import psutil

    info = {
        "model": platform.processor() or platform.machine() or "unknown",
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "platform": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }
    print(f"  Model            : {info['model']}")
    print(f"  Physical cores   : {info['physical_cores']}")
    print(f"  Logical cores    : {info['logical_cores']}")
    print(f"  Platform         : {info['platform']}")
    print(f"  Python           : {info['python']}")
    return info


def detect_ram() -> dict:
    import psutil

    vm = psutil.virtual_memory()
    total_gb = vm.total / 1e9
    avail_gb = vm.available / 1e9
    print(f"  Total RAM        : {total_gb:6.2f} GB")
    print(f"  Available RAM    : {avail_gb:6.2f} GB")
    return {"total_gb": round(total_gb, 2), "available_gb": round(avail_gb, 2),
            "available_bytes": int(vm.available)}


def detect_gpu() -> dict:
    info = {
        "cuda_available": False,
        "device_name": None,
        "vram_gb": None,
        "lightning_gpu_available": False,
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_gb"] = round(props.total_memory / 1e9, 2)
    except Exception as exc:  # noqa: BLE001
        print(f"  (torch unavailable for CUDA probe: {type(exc).__name__})")

    # PennyLane lightning.gpu probe (independent of torch CUDA).
    try:
        import pennylane as qml

        try:
            _ = qml.device("lightning.gpu", wires=1)
            info["lightning_gpu_available"] = True
        except Exception:
            info["lightning_gpu_available"] = False
    except Exception:
        info["lightning_gpu_available"] = False

    print(f"  CUDA available   : {info['cuda_available']}")
    print(f"  GPU device       : {info['device_name']}")
    print(f"  VRAM             : {info['vram_gb']} GB" if info["vram_gb"] else "  VRAM             : n/a")
    print(f"  lightning.gpu    : {info['lightning_gpu_available']}")
    return info


def detect_disk() -> dict:
    usage = shutil.disk_usage(str(ROOT))
    free_gb = usage.free / 1e9
    print(f"  Free disk (cwd)  : {free_gb:6.2f} GB")
    return {"free_gb": round(free_gb, 2)}


def report_versions() -> dict:
    libs = {
        "torch": "torch",
        "torch_geometric": "torch_geometric",
        "pennylane": "pennylane",
        "pennylane_lightning": "pennylane_lightning",
        "numpy": "numpy",
        "scikit-learn": "sklearn",
        "matplotlib": "matplotlib",
        "pandas": "pandas",
        "networkx": "networkx",
        "psutil": "psutil",
        "yaml": "yaml",
    }
    versions = {}
    for label, mod in libs.items():
        # Coerce to plain str: some libs (e.g. torch) expose a str *subclass*
        # (TorchVersion) that yaml.safe_dump cannot represent.
        v = str(_try_version(mod))
        versions[label] = v
        print(f"  {label:22s}: {v}")
    return versions


def max_qubits_for_ram(available_bytes: int) -> int:
    """Largest n with 2**n * BYTES_PER_AMPLITUDE * SAFETY_MULTIPLIER <= 25% avail RAM."""
    budget = available_bytes * RAM_FRACTION_CAP
    n = 0
    while True:
        need = (2 ** (n + 1)) * BYTES_PER_AMPLITUDE * SAFETY_MULTIPLIER
        if need > budget:
            break
        n += 1
        if n >= 34:  # hard ceiling; nothing local goes here
            break
    return n


def derive_config(ram: dict, gpu: dict, cpu: dict) -> dict:
    max_qubits = max_qubits_for_ram(ram["available_bytes"])

    # Backend selection.
    if gpu["cuda_available"] and gpu["lightning_gpu_available"]:
        # Use GPU only when circuits are large enough to amortize launch overhead.
        backend = "lightning.gpu"
        backend_note = (
            f"lightning.gpu selected; will fall back to lightning.qubit for "
            f"n_qubits < {GPU_QUBIT_THRESHOLD} (GPU overhead dominates small circuits)."
        )
        cpu_fallback = "lightning.qubit"
    else:
        backend = "lightning.qubit"
        backend_note = "CPU statevector via lightning.qubit (adjoint gradients, exact)."
        cpu_fallback = "lightning.qubit"

    diff_method = "adjoint"  # exact, fast; parameter-shift only on explicit request

    # Batch size auto-scaled by available RAM (coarse tiers).
    avail = ram["available_gb"]
    if avail < 4:
        batch_size = 8
    elif avail < 8:
        batch_size = 16
    elif avail < 16:
        batch_size = 32
    else:
        batch_size = 64

    # Leave one logical core for the OS; cap parallelism for simulator stability.
    logical = cpu["logical_cores"] or 1
    n_jobs = max(1, min(logical - 1, 8))

    statevector_bytes = (2 ** max_qubits) * BYTES_PER_AMPLITUDE if max_qubits else 0

    effective_cap = min(EFFECTIVE_QUBIT_CAP, max_qubits)

    return {
        "MAX_QUBITS": max_qubits,
        "EFFECTIVE_QUBIT_CAP": effective_cap,
        "backend": backend,
        "cpu_fallback_backend": cpu_fallback,
        "gpu_qubit_threshold": GPU_QUBIT_THRESHOLD,
        "diff_method": diff_method,
        "shots": None,  # exact expectation values
        "batch_size": batch_size,
        "n_jobs": n_jobs,
        "backend_note": backend_note,
        "_derivation": {
            "bytes_per_amplitude": BYTES_PER_AMPLITUDE,
            "safety_multiplier": SAFETY_MULTIPLIER,
            "ram_fraction_cap": RAM_FRACTION_CAP,
            "available_ram_gb": ram["available_gb"],
            "statevector_bytes_at_max": int(statevector_bytes),
            "statevector_mb_at_max": round(statevector_bytes / 1e6, 3),
            "live_estimate_mb_at_max": round(
                statevector_bytes * SAFETY_MULTIPLIER / 1e6, 3),
        },
    }


def write_yaml(config: dict, audit: dict) -> None:
    import yaml

    payload = {
        "auto_config": config,
        "audit": audit,
        "_meta": {
            "generated_by": "scripts/00_hardware_audit.py",
            "note": "Regenerate on any hardware change. Do not exceed MAX_QUBITS.",
        },
    }
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False, default_flow_style=False)
    print(f"\n  Wrote {CONFIG_PATH.relative_to(ROOT)}")


def main() -> int:
    print("QGNN vs GNN — Phase 0: Hardware & Environment Audit")

    _hr("CPU")
    cpu = detect_cpu()
    _hr("RAM")
    ram = detect_ram()
    _hr("GPU")
    gpu = detect_gpu()
    _hr("DISK")
    disk = detect_disk()
    _hr("LIBRARY VERSIONS")
    versions = report_versions()

    _hr("DERIVED CONFIG")
    config = derive_config(ram, gpu, cpu)
    d = config["_derivation"]
    print(f"  MAX_QUBITS       : {config['MAX_QUBITS']}  (hard memory guard)")
    print(f"  EFFECTIVE_CAP    : {config['EFFECTIVE_QUBIT_CAP']}  "
          f"(graphs filtered to this; runtime-practical)")
    print(f"    -> statevector : {d['statevector_mb_at_max']:.3f} MB exact")
    print(f"    -> live est.   : {d['live_estimate_mb_at_max']:.3f} MB "
          f"(x{SAFETY_MULTIPLIER} autodiff), budget = "
          f"{RAM_FRACTION_CAP*100:.0f}% of {ram['available_gb']:.2f} GB avail")
    print(f"  backend          : {config['backend']}")
    print(f"  diff_method      : {config['diff_method']}")
    print(f"  shots            : {config['shots']} (exact expectation values)")
    print(f"  batch_size       : {config['batch_size']}")
    print(f"  n_jobs           : {config['n_jobs']}")
    print(f"  note             : {config['backend_note']}")

    audit = {"cpu": cpu, "ram": ram, "gpu": gpu, "disk": disk, "versions": versions}

    try:
        write_yaml(config, audit)
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] could not write YAML ({type(exc).__name__}: {exc})")

    _hr("GATE")
    if config["MAX_QUBITS"] < MIN_USEFUL_QUBITS:
        print(f"  HALT: MAX_QUBITS = {config['MAX_QUBITS']} < {MIN_USEFUL_QUBITS}.")
        print("  The QGNN<->GNN comparison is not meaningful below 8 qubits.")
        print("  Free RAM or move to a larger machine, then re-run. Awaiting input.")
        return 2

    missing = [k for k, v in versions.items() if "NOT INSTALLED" in str(v)]
    if missing:
        print("  [INFO] Heavy stack not yet installed: " + ", ".join(missing))
        print("  Install with: pip install -r requirements.txt")
    print(f"  OK: MAX_QUBITS = {config['MAX_QUBITS']} >= {MIN_USEFUL_QUBITS}. "
          "Ready to proceed once confirmed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

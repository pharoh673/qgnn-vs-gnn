"""Load the Phase-0 auto-config and expose project paths.

Single source of truth for MAX_QUBITS / EFFECTIVE_QUBIT_CAP / backend etc. so no
model code hard-codes hardware assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "auto_config.yaml"

# Project directories (created on demand by callers).
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CONFIGS_DIR = ROOT / "configs"


@dataclass(frozen=True)
class AutoConfig:
    max_qubits: int
    effective_qubit_cap: int
    backend: str
    cpu_fallback_backend: str
    gpu_qubit_threshold: int
    diff_method: str
    shots: object  # None for exact
    batch_size: int
    n_jobs: int

    @property
    def qubit_cap(self) -> int:
        """The cap graphs are actually filtered to (never exceeds memory guard)."""
        return min(self.effective_qubit_cap, self.max_qubits)


def load_auto_config(path: Path = CONFIG_PATH) -> AutoConfig:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing — run scripts/00_hardware_audit.py first."
        )
    with open(path, "r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh)
    ac = payload["auto_config"]
    return AutoConfig(
        max_qubits=int(ac["MAX_QUBITS"]),
        effective_qubit_cap=int(ac.get("EFFECTIVE_QUBIT_CAP", ac["MAX_QUBITS"])),
        backend=ac["backend"],
        cpu_fallback_backend=ac.get("cpu_fallback_backend", "lightning.qubit"),
        gpu_qubit_threshold=int(ac.get("gpu_qubit_threshold", 18)),
        diff_method=ac["diff_method"],
        shots=ac["shots"],
        batch_size=int(ac["batch_size"]),
        n_jobs=int(ac["n_jobs"]),
    )

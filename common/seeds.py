"""Reproducibility helpers: seed every RNG and report what was set.

Fairness requirement: identical seeds across models. Call seed_everything(s)
at the start of each run; it sets Python, NumPy, torch (CPU+CUDA), and PennyLane
(which uses NumPy's global RNG) and enables deterministic torch where feasible.
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> int:
    """Seed all RNGs used in this project. Returns the seed for logging."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            # Deterministic algorithms where available; don't hard-fail if a
            # particular op lacks a deterministic kernel.
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001 - torch may be absent in some contexts
        pass

    return seed

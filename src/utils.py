"""Reproducibility helpers shared by entry scripts."""
from __future__ import annotations

import os
import random

from .config import SEED


def set_seed(seed: int | None = None) -> int:
    """Set Python / NumPy / PyTorch seeds for reproducibility.

    The RAG pipeline is deterministic (temperature=0, greedy decoding,
    IndexFlatIP), so this mainly guards any library-level randomness.
    """
    s = SEED if seed is None else int(seed)
    random.seed(s)
    os.environ["PYTHONHASHSEED"] = str(s)
    try:
        import numpy as np

        np.random.seed(s)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except Exception:
        pass
    return s


__all__ = ["set_seed"]

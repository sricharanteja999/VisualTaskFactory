from __future__ import annotations

import hashlib
import random
import numpy as np


def _derive_seed_int(seed: int, salt: str = "") -> int:
    digest = hashlib.sha256(f"{seed}:{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def make_rng(seed: int, salt: str = "") -> random.Random:
    """Return an isolated, cross-platform deterministic Python Random instance."""
    return random.Random(_derive_seed_int(seed, salt))


def make_np_rng(seed: int, salt: str = "") -> np.random.Generator:
    """Return an isolated, deterministic NumPy PCG64 Generator instance."""
    return np.random.default_rng(_derive_seed_int(seed, salt))

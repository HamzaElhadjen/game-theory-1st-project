"""Utilitaires communs de reproductibilité."""

from __future__ import annotations

import numpy as np


def seeded_rng(seed: int) -> np.random.Generator:
    """Crée un générateur NumPy explicite à partir d'une graine enregistrée."""
    return np.random.default_rng(int(seed))

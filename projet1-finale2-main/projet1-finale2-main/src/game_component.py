"""Jeu de congestion et dynamique du réplicateur pour choisir les mutations."""

from __future__ import annotations

import numpy as np


def normalize_gain(parent_value: float, child_value: float,
                   epsilon: float = 1e-12) -> float:
    """Gain relatif de minimisation borné dans [0, 1]."""
    raw = max(0.0, float(parent_value) - float(child_value))
    return float(np.clip(raw / (abs(float(parent_value)) + epsilon), 0.0, 1.0))


def normalize_generation_rewards(rewards: np.ndarray,
                                 epsilon: float = 1e-12) -> np.ndarray:
    """Met les récompenses d'une génération à l'échelle de leur maximum."""
    values = np.asarray(rewards, dtype=float)
    if values.ndim != 1:
        raise ValueError("Les récompenses doivent former un vecteur.")
    if np.any(~np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("Les récompenses doivent être finies et positives.")
    maximum = float(np.max(values)) if values.size else 0.0
    if maximum <= epsilon:
        return np.zeros_like(values)
    return np.clip(values / maximum, 0.0, 1.0)


def payoff_matrix(rewards: np.ndarray, congestion: float) -> np.ndarray:
    """Matrice de gain bornée d'un jeu symétrique de congestion."""
    rewards = np.asarray(rewards, dtype=float)
    if rewards.ndim != 1 or rewards.size < 2:
        raise ValueError("Il faut au moins deux stratégies.")
    if not 0.0 <= congestion <= 1.0:
        raise ValueError("Le coût de congestion doit être dans [0, 1].")
    if np.any((rewards < 0.0) | (rewards > 1.0)):
        raise ValueError("Les récompenses doivent être normalisées dans [0, 1].")
    count = rewards.size
    same_strategy = np.eye(count, dtype=float)
    matrix = (rewards[:, None] + congestion * (1.0 - same_strategy))
    return matrix / (1.0 + congestion)


def replicator_update(probabilities: np.ndarray, rewards: np.ndarray,
                      learning_rate: float, congestion: float,
                      probability_floor: float = 0.10) -> np.ndarray:
    """Mise à jour multiplicative avec plancher uniforme anti-disparition."""
    x = np.asarray(probabilities, dtype=float)
    if x.ndim != 1 or np.any(x <= 0.0):
        raise ValueError("Les fréquences doivent être strictement positives.")
    if not np.isclose(np.sum(x), 1.0):
        raise ValueError("Les fréquences initiales doivent sommer à un.")
    if learning_rate < 0.0:
        raise ValueError("Le taux d'apprentissage ne peut pas être négatif.")
    if not 0.0 <= probability_floor < 1.0:
        raise ValueError("Le plancher doit appartenir à [0, 1).")
    matrix = payoff_matrix(rewards, congestion)
    expected = matrix @ x
    mean_payoff = float(x @ expected)
    logits = np.log(x) + learning_rate * (expected - mean_payoff)
    logits -= float(np.max(logits))
    selected = np.exp(logits)
    selected /= np.sum(selected)
    result = ((1.0 - probability_floor) * selected
              + probability_floor / x.size)
    result /= np.sum(result)
    return result


def equilibrium_distribution(rewards: np.ndarray, congestion: float) -> np.ndarray:
    """Fixed point with equal active utilities, projected onto the simplex."""
    values = np.asarray(rewards, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("Il faut au moins deux récompenses.")
    if np.any(~np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("Les récompenses doivent être finies et positives.")
    if not 0.0 <= congestion <= 1.0:
        raise ValueError("Le coût de congestion doit être dans [0, 1].")
    count = values.size
    if congestion == 0.0:
        winners = np.isclose(values, np.max(values), rtol=0.0, atol=1e-14)
        result = winners.astype(float)
        return result / np.sum(result)

    order = np.argsort(values)[::-1]
    sorted_values = values[order]
    for active_count in range(count, 0, -1):
        active = sorted_values[:active_count]
        level = (float(np.sum(active)) - congestion) / active_count
        lower_active = float(active[-1])
        next_value = (float(sorted_values[active_count])
                      if active_count < count else -np.inf)
        if lower_active >= level and next_value <= level:
            selected = np.maximum(active - level, 0.0) / congestion
            result = np.zeros(count, dtype=float)
            result[order[:active_count]] = selected
            total = float(np.sum(result))
            if total > 0.0:
                result /= total
                return result
    # Equal rewards make the full support uniform.
    return np.full(count, 1.0 / count, dtype=float)

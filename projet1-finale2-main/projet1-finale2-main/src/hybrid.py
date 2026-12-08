"""Constructeur de l'AG hybride avec composant jeu évolutionnaire."""

from __future__ import annotations

from .base_algo import GeneticAlgorithm
from .operator_selectors import GameSelector


def make_hybrid(n_operators: int = 5, learning_rate: float = 0.35,
                congestion: float = 0.25, probability_floor: float = 0.10,
                reward_scaling: str = "generation_max",
                operator_pool: str = "full", credit: str = "best_parent",
                update_every: int = 10, v1_mode: bool = False,
                **kwargs) -> GeneticAlgorithm:
    """Build a GA with a separable evolutionary-game selector."""
    if v1_mode:
        n_operators = 2
        operator_pool = "v1"
        credit = "parent1"
        update_every = int(kwargs.get("population_size", 30))
    selector = GameSelector(n_operators, learning_rate, congestion,
                            probability_floor, reward_scaling)
    return GeneticAlgorithm(selector=selector, operator_pool=operator_pool,
                            credit=credit, update_every=update_every,
                            v1_mode=v1_mode, **kwargs)


def make_legacy_hybrid(**kwargs) -> GeneticAlgorithm:
    """Build the v1 reward-memory variant for explicit ablation runs."""
    kwargs.setdefault("n_operators", 2)
    kwargs.setdefault("operator_pool", "v1")
    kwargs.setdefault("credit", "parent1")
    kwargs.setdefault("reward_scaling", "parent_relative")
    return make_hybrid(**kwargs)

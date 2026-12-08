"""Fonctions de test continues, toutes formulées en minimisation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np


@dataclass(frozen=True)
class ContinuousProblem:
    """Fonction continue séparable par son interface, avec boîte de recherche."""

    name: str
    dimension: int
    bounds: Tuple[float, float]
    target: float
    optimum: float
    function: Callable[[np.ndarray], float]
    kind: str = "continuous"

    def operator_names(self, pool: str = "full"):
        if pool == "v1":
            return ("sigma=0.1*range", "gene_reset")
        if pool != "full":
            raise ValueError("Pool d'opérateurs continu inconnu: " + pool)
        return ("sigma=0.01*range", "sigma=0.1*range",
                "sigma=0.3*range", "cauchy", "gene_reset")

    def evaluate(self, x: np.ndarray) -> float:
        return float(self.function(np.asarray(x, dtype=float)))

    def initialize(self, rng: np.random.Generator) -> np.ndarray:
        low, high = self.bounds
        return rng.uniform(low, high, size=self.dimension)

    def crossover(self, a: np.ndarray, b: np.ndarray,
                  rng: np.random.Generator) -> np.ndarray:
        # Croisement arithmétique avec extrapolation modérée.
        alpha = rng.uniform(-0.15, 1.15, size=self.dimension)
        return np.clip(alpha * a + (1.0 - alpha) * b, *self.bounds)

    def mutate(self, child: np.ndarray, operator: int,
               rng: np.random.Generator, pool: str = "v1") -> np.ndarray:
        low, high = self.bounds
        result = np.array(child, dtype=float, copy=True)
        mask = rng.random(self.dimension) < max(1.0 / self.dimension, 0.1)
        if not np.any(mask):
            mask[int(rng.integers(self.dimension))] = True
        if pool == "v1" and operator == 0:
            result[mask] += rng.normal(0.0, 0.10 * (high - low),
                                       size=int(np.sum(mask)))
        elif pool == "v1" and operator == 1:
            result[mask] = rng.uniform(low, high, size=int(np.sum(mask)))
        elif pool == "full" and operator in (0, 1, 2):
            scales = (0.01, 0.10, 0.30)
            result[mask] += rng.normal(0.0, scales[operator] * (high - low),
                                       size=int(np.sum(mask)))
        elif pool == "full" and operator == 3:
            result[mask] += (rng.standard_cauchy(size=int(np.sum(mask)))
                             * 0.01 * (high - low))
        elif pool == "full" and operator == 4:
            result[mask] = rng.uniform(low, high, size=int(np.sum(mask)))
        else:
            raise ValueError("Opérateur continu inconnu")
        return np.clip(result, low, high)


def sphere(x: np.ndarray) -> float:
    return float(np.dot(x, x))


def rastrigin(x: np.ndarray) -> float:
    d = x.size
    return float(10.0 * d + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x)))


def rosenbrock(x: np.ndarray) -> float:
    if x.size < 2:
        return float((1.0 - x[0]) ** 2)
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2
                        + (1.0 - x[:-1]) ** 2))


def make_continuous(name: str, dimension: int = 10) -> ContinuousProblem:
    """Construit une fonction test et son seuil de succès opérationnel."""
    key = name.lower()
    if key == "sphere":
        return ContinuousProblem("sphere", dimension, (-5.12, 5.12), 1e-3,
                                 0.0, sphere)
    if key == "rastrigin":
        # Seuil pratique fixe, différent de l'optimum analytique nul.
        return ContinuousProblem("rastrigin", dimension, (-5.12, 5.12), 10.0,
                                 0.0, rastrigin)
    if key == "rosenbrock":
        return ContinuousProblem("rosenbrock", dimension, (-2.0, 2.0), 50.0,
                                 0.0, rosenbrock)
    if key == "ackley":
        return ContinuousProblem("ackley", dimension, (-32.768, 32.768), 1.0,
                                 0.0, ackley)
    if key == "griewank":
        return ContinuousProblem("griewank", dimension, (-600.0, 600.0), 0.1,
                                 0.0, griewank)
    if key == "schwefel":
        return ContinuousProblem("schwefel", dimension, (-500.0, 500.0), 100.0,
                                 0.0, schwefel)
    if key == "levy":
        return ContinuousProblem("levy", dimension, (-10.0, 10.0), 1.0,
                                 0.0, levy)
    raise ValueError("Fonction continue inconnue: " + name)


def ackley(x: np.ndarray) -> float:
    values = np.asarray(x, dtype=float)
    return float(-20.0 * np.exp(-0.2 * np.sqrt(np.mean(values * values)))
                 - np.exp(np.mean(np.cos(2.0 * np.pi * values)))
                 + 20.0 + np.e)


def griewank(x: np.ndarray) -> float:
    values = np.asarray(x, dtype=float)
    indices = np.sqrt(np.arange(1, values.size + 1, dtype=float))
    return float(1.0 + np.sum(values * values) / 4000.0
                 - np.prod(np.cos(values / indices)))


def schwefel(x: np.ndarray) -> float:
    values = np.asarray(x, dtype=float)
    return float(418.9828872724338 * values.size
                 - np.sum(values * np.sin(np.sqrt(np.abs(values)))))


def levy(x: np.ndarray) -> float:
    values = np.asarray(x, dtype=float)
    w = 1.0 + (values - 1.0) / 4.0
    first = np.sin(np.pi * w[0]) ** 2
    middle = np.sum((w[:-1] - 1.0) ** 2
                    * (1.0 + 10.0 * np.sin(np.pi * w[:-1] + 1.0) ** 2))
    last = (w[-1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * w[-1]) ** 2)
    return float(first + middle + last)

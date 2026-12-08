"""Genetic algorithm whose variation policy is supplied by a selector."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from .game_component import normalize_gain
from .operator_selectors import (FixedSelector, GameSelector,
                                 OperatorSelector, RegretMatchingSelector,
                                 RouletteSelector,
                                 SingleOperatorSelector)
from .utils import seeded_rng


class GeneticAlgorithm:
    """Elitist GA; selection policy and operator pool are injected."""

    def __init__(self, population_size: int = 30, evaluation_budget: int = 2400,
                 seed: int = 1, target: Optional[float] = None,
                 selector: Optional[OperatorSelector] = None,
                 algorithm: Optional[str] = None, learning_rate: float = 0.35,
                 congestion: float = 0.25, probability_floor: float = 0.10,
                 reward_scaling: str = "generation_max",
                 operator_pool: Optional[str] = None,
                 credit: Optional[str] = None, update_every: Optional[int] = None,
                 nn_seeding: bool = False, nn_fraction: float = 0.10,
                 v1_mode: bool = False, tournament_size: int = 3):
        self.population_size = int(population_size)
        self.evaluation_budget = int(evaluation_budget)
        self.seed = int(seed)
        self.target = target
        self.learning_rate = float(learning_rate)
        self.congestion = float(congestion)
        self.probability_floor = float(probability_floor)
        self.v1_mode = bool(v1_mode)
        self.operator_pool = operator_pool or ("v1" if self.v1_mode else "full")
        self.credit = credit or ("parent1" if self.v1_mode else "best_parent")
        self.update_every = int(update_every or
                                (self.population_size if self.v1_mode else 10))
        self.nn_seeding = bool(nn_seeding)
        self.nn_fraction = float(nn_fraction)
        self.tournament_size = int(tournament_size)
        if self.population_size < 2 or self.evaluation_budget < self.population_size:
            raise ValueError("Le budget doit couvrir une population d'au moins 2.")
        if self.credit not in ("parent1", "best_parent", "pre_mutation"):
            raise ValueError("Mode de crédit inconnu: " + str(self.credit))
        if self.update_every < 1:
            raise ValueError("update_every doit être positif.")
        if not 0.0 <= self.nn_fraction <= 1.0:
            raise ValueError("nn_fraction doit appartenir à [0, 1].")
        if self.tournament_size < 1:
            raise ValueError("La taille du tournoi doit être positive.")

        if selector is None:
            if algorithm in (None, "game"):
                selector = GameSelector(2 if self.v1_mode else 5,
                                        learning_rate, congestion,
                                        probability_floor, reward_scaling)
            elif algorithm == "game_legacy":
                selector = GameSelector(2, learning_rate, congestion,
                                        probability_floor, "parent_relative")
            elif algorithm == "roulette":
                selector = RouletteSelector(2 if self.v1_mode else 5,
                                            probability_floor)
            elif algorithm == "regret_matching":
                selector = RegretMatchingSelector(2 if self.v1_mode else 5,
                                                  probability_floor)
            elif algorithm == "fixed":
                selector = FixedSelector(2 if self.v1_mode else 5,
                                         probability_floor)
            elif algorithm.startswith("single:"):
                selected_index = int(algorithm.split(":", 1)[1])
                selector = SingleOperatorSelector(5, selected_index)
            else:
                raise ValueError("Sélecteur inconnu: " + str(algorithm))
        self.selector = selector
        self.algorithm = selector.name
        expected_count = 2 if self.operator_pool == "v1" else 5
        if selector.n_operators != expected_count:
            raise ValueError("Le nombre d'opérateurs du sélecteur ne correspond "
                             "pas au pool %s (%d requis, %d reçu)." %
                             (self.operator_pool, expected_count,
                              selector.n_operators))

    @staticmethod
    def _tournament(fitness: np.ndarray, rng: np.random.Generator,
                    tournament_size: int = 3) -> int:
        candidates = rng.integers(0, len(fitness),
                                  size=min(tournament_size, len(fitness)))
        return int(candidates[np.argmin(fitness[candidates])])

    def run(self, problem) -> Dict[str, object]:
        """Run one fixed evaluation budget, including pre-mutation credit cost."""
        start = time.perf_counter()
        rng = seeded_rng(self.seed)
        count = min(self.population_size, self.evaluation_budget)
        population = []
        initial_fitness = []
        first_hit = np.nan
        nn_count = (int(round(count * self.nn_fraction))
                    if self.nn_seeding and getattr(problem, "kind", None) == "tsp"
                    else 0)
        for index in range(count):
            if index < nn_count and hasattr(problem, "nearest_neighbor_tour"):
                individual = problem.nearest_neighbor_tour(
                    start_city=int(rng.integers(problem.dimension)))
            else:
                individual = problem.initialize(rng)
            value = float(problem.evaluate(individual))
            population.append(individual)
            initial_fitness.append(value)
            if np.isnan(first_hit) and self.target is not None and value <= self.target:
                first_hit = index + 1
        fitness = np.asarray(initial_fitness, dtype=float)
        evaluations = count
        history: List[Dict[str, object]] = []
        pending_reward_sums = np.zeros(self.selector.n_operators, dtype=float)
        pending_reward_counts = np.zeros(self.selector.n_operators, dtype=float)
        pending_uses = np.zeros(self.selector.n_operators, dtype=float)
        pending_children = 0
        pre_mutation_evaluations = 0
        offspring_evaluations = 0

        def record(used: np.ndarray, raw_rewards: np.ndarray,
                   improved_fraction: float) -> None:
            probabilities = self.selector.probabilities()
            equilibrium = (self.selector.equilibrium()
                           if self.selector.name == "game" else
                           np.full(self.selector.n_operators, np.nan))
            row = {
                "evaluations": int(evaluations),
                "generation": len(history),
                "best": float(np.min(fitness)),
                "mean": float(np.mean(fitness)),
                "improved_frac": float(improved_fraction),
                "equilibrium_distance": float(np.linalg.norm(
                    probabilities - self.selector.equilibrium()))
                    if self.selector.name == "game" else float("nan"),
            }
            for index, value in enumerate(probabilities):
                row["p_%d" % index] = float(value)
                row["use_%d" % index] = float(used[index])
                row["r_%d_raw" % index] = float(raw_rewards[index])
                row["eq_%d" % index] = float(equilibrium[index])
            history.append(row)

        record(np.zeros(self.selector.n_operators),
               np.zeros(self.selector.n_operators), 0.0)
        while evaluations < self.evaluation_budget:
            generation_children = []
            generation_fitness = []
            generation_operators = []
            generation_rewards = []
            generation_improved = []
            batch_size = self.population_size
            for _ in range(batch_size):
                remaining = self.evaluation_budget - evaluations
                if remaining <= 0:
                    break
                p1_idx = self._tournament(fitness, rng, self.tournament_size)
                p2_idx = self._tournament(fitness, rng, self.tournament_size)
                parent1_value = float(fitness[p1_idx])
                parent2_value = float(fitness[p2_idx])
                crossover_child = problem.crossover(
                    population[p1_idx], population[p2_idx], rng)
                if self.credit == "pre_mutation":
                    pre_value = float(problem.evaluate(crossover_child))
                    evaluations += 1
                    pre_mutation_evaluations += 1
                    if np.isnan(first_hit) and self.target is not None \
                            and pre_value <= self.target:
                        first_hit = evaluations
                    if evaluations >= self.evaluation_budget:
                        # Odd remaining budgets end with a measured crossover-only
                        # candidate; its evaluation is still charged to the budget.
                        generation_children.append(crossover_child)
                        generation_fitness.append(pre_value)
                        generation_operators.append(-1)
                        generation_rewards.append(0.0)
                        generation_improved.append(0)
                        continue
                    credit_reference = pre_value
                elif self.credit == "best_parent":
                    credit_reference = min(parent1_value, parent2_value)
                else:
                    credit_reference = parent1_value

                operator = self.selector.choose(rng)
                child = problem.mutate(crossover_child, operator, rng,
                                       pool=self.operator_pool)
                value = float(problem.evaluate(child))
                evaluations += 1
                offspring_evaluations += 1
                if np.isnan(first_hit) and self.target is not None and value <= self.target:
                    first_hit = evaluations
                reward = normalize_gain(credit_reference, value)
                generation_children.append(child)
                generation_fitness.append(value)
                generation_operators.append(operator)
                generation_rewards.append(reward)
                generation_improved.append(int(value < credit_reference))

                pending_reward_sums[operator] += reward
                pending_reward_counts[operator] += 1.0
                pending_uses[operator] += 1.0
                pending_children += 1
                if pending_children >= self.update_every:
                    means = np.divide(
                        pending_reward_sums, pending_reward_counts,
                        out=np.zeros_like(pending_reward_sums),
                        where=pending_reward_counts > 0.0)
                    self.selector.update({
                        "rewards": means,
                        "used": pending_uses / float(pending_children),
                        "n_children": pending_children,
                    })
                    pending_reward_sums.fill(0.0)
                    pending_reward_counts.fill(0.0)
                    pending_uses.fill(0.0)
                    pending_children = 0

            if not generation_children:
                break
            old_count = len(population)
            combined_population = population + generation_children
            combined_fitness = np.concatenate((
                fitness, np.asarray(generation_fitness, dtype=float)))
            keep = np.argsort(combined_fitness, kind="stable")[:old_count]
            population = [combined_population[int(i)] for i in keep]
            fitness = combined_fitness[keep]
            used = np.bincount(
                [operator for operator in generation_operators if operator >= 0],
                minlength=self.selector.n_operators).astype(float)
            if np.sum(used) > 0.0:
                used /= np.sum(used)
            raw_sums = np.zeros(self.selector.n_operators, dtype=float)
            raw_counts = np.zeros(self.selector.n_operators, dtype=float)
            for operator, reward in zip(generation_operators, generation_rewards):
                if operator >= 0:
                    raw_sums[operator] += reward
                    raw_counts[operator] += 1.0
            raw_means = np.divide(raw_sums, raw_counts,
                                  out=np.zeros_like(raw_sums),
                                  where=raw_counts > 0.0)
            record(used, raw_means,
                   float(np.mean(generation_improved))
                   if generation_improved else 0.0)

        if pending_children:
            means = np.divide(
                pending_reward_sums, pending_reward_counts,
                out=np.zeros_like(pending_reward_sums),
                where=pending_reward_counts > 0.0)
            self.selector.update({
                "rewards": means,
                "used": pending_uses / float(pending_children),
                "n_children": pending_children,
            })
            if history:
                probabilities = self.selector.probabilities()
                equilibrium = self.selector.equilibrium()
                for index, value in enumerate(probabilities):
                    history[-1]["p_%d" % index] = float(value)
                    history[-1]["eq_%d" % index] = float(equilibrium[index])
                if self.selector.name == "game":
                    history[-1]["equilibrium_distance"] = float(np.linalg.norm(
                        probabilities - self.selector.equilibrium()))

        elapsed = time.perf_counter() - start
        return {
            "algorithm": self.selector.name,
            "reward_scaling": getattr(self.selector, "reward_scaling", None),
            "problem": problem.name,
            "seed": self.seed,
            "evaluations": evaluations,
            "initial_evaluations": count,
            "pre_mutation_evaluations": pre_mutation_evaluations,
            "offspring_evaluations": offspring_evaluations,
            "best": float(np.min(fitness)),
            "mean_population": float(np.mean(fitness)),
            "success": int(self.target is not None and np.min(fitness) <= self.target),
            "target": float(self.target) if self.target is not None else np.nan,
            "evals_to_target": float(first_hit),
            "seconds": float(elapsed),
            "credit": self.credit,
            "update_every": self.update_every,
            "operator_pool": self.operator_pool,
            "nn_seeding": int(self.nn_seeding),
            "history": history,
        }

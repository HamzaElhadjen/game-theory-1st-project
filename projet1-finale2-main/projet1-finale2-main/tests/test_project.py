"""Tests unitaires : optima, permutations, normalisation et exÃ©cution."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.base_algo import GeneticAlgorithm
from src.operator_selectors import (FixedSelector, RouletteSelector,
                                    GameSelector, SingleOperatorSelector)
from src.game_component import (normalize_gain, normalize_generation_rewards,
                                payoff_matrix, replicator_update,
                                equilibrium_distribution)
from src.problems.continu import make_continuous
from src.problems.tsp import (load_tsplib_euc_2d, make_tsp, make_tsplib,
                              make_tsplib_berlin52, nearest_neighbor_length)
import csv


class ContinuousTests(unittest.TestCase):
    def test_known_optima(self):
        self.assertAlmostEqual(make_continuous("sphere", 10).evaluate(np.zeros(10)), 0.0)
        self.assertAlmostEqual(make_continuous("rastrigin", 10).evaluate(np.zeros(10)), 0.0)
        self.assertAlmostEqual(make_continuous("rosenbrock", 10).evaluate(np.ones(10)), 0.0)

    def test_initialization_is_bounded_and_seeded(self):
        problem = make_continuous("rastrigin", 10)
        a = problem.initialize(np.random.default_rng(10))
        b = problem.initialize(np.random.default_rng(10))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.all(a >= problem.bounds[0]))
        self.assertTrue(np.all(a <= problem.bounds[1]))


class TSPTests(unittest.TestCase):
    def test_operators_preserve_valid_route(self):
        problem = make_tsp(20, 31)
        rng = np.random.default_rng(7)
        a = problem.initialize(rng)
        b = problem.initialize(rng)
        child = problem.crossover(a, b, rng)
        self.assertEqual(set(child.tolist()), set(range(20)))
        for operator in (0, 1):
            mutated = problem.mutate(child, operator, rng)
            self.assertEqual(set(mutated.tolist()), set(range(20)))
            self.assertTrue(np.isfinite(problem.evaluate(mutated)))

    def test_tsp_target_is_reproducible_feasible_tour(self):
        p1 = make_tsp(20, 99)
        p2 = make_tsp(20, 99)
        self.assertEqual(p1.target, p2.target)
        self.assertEqual(p1.target, nearest_neighbor_length(p1.coordinates))
        self.assertGreater(p1.target, 0)

    def test_tsplib_berlin52_and_euc_2d_rounding(self):
        problem = make_tsplib_berlin52()
        self.assertEqual(problem.dimension, 52)
        self.assertEqual(problem.source, "TSPLIB95 berlin52")
        self.assertTrue(problem.round_distances)
        route = np.arange(52)
        self.assertAlmostEqual(problem.target,
                               nearest_neighbor_length(problem.coordinates, True))
        self.assertGreater(problem.evaluate(route), 0.0)
        self.assertEqual(problem.optimum, 7542.0)

    def test_all_shipped_tsplib_loaders(self):
        expected = {"eil51": (51, 426.0), "berlin52": (52, 7542.0),
                    "st70": (70, 675.0), "kroA100": (100, 21282.0)}
        for name, (dimension, optimum) in expected.items():
            problem = make_tsplib(name)
            self.assertEqual(problem.dimension, dimension)
            self.assertEqual(problem.optimum, optimum)

    def test_tsplib_loader_orders_city_ids(self):
        path = ROOT / "tests" / "small_unsorted.tsp"
        path.write_text(
            "NAME: tiny\nTYPE: TSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EUC_2D\n"
            "NODE_COORD_SECTION\n3 3 0\n1 1 0\n2 2 0\nEOF\n",
            encoding="utf-8")
        try:
            problem = load_tsplib_euc_2d(path)
            np.testing.assert_array_equal(problem.coordinates,
                                          [[1, 0], [2, 0], [3, 0]])
        finally:
            path.unlink(missing_ok=True)

    def test_all_tsp_operators_and_nearest_neighbor_tour_are_permutations(self):
        problem = make_tsp(20, 31)
        rng = np.random.default_rng(7)
        route = np.arange(problem.dimension)
        for start in range(problem.dimension):
            tour = problem.nearest_neighbor_tour(start)
            self.assertEqual(set(tour.tolist()), set(range(problem.dimension)))
        for operator in range(5):
            mutated = problem.mutate(route, operator, rng, pool="full")
            self.assertEqual(set(mutated.tolist()), set(range(problem.dimension)))


class GameTests(unittest.TestCase):
    def test_gain_is_clipped_and_normalized(self):
        self.assertAlmostEqual(normalize_gain(10, 8), 0.2)
        self.assertEqual(normalize_gain(10, 11), 0.0)
        self.assertEqual(normalize_gain(1, -10), 1.0)

    def test_generation_reward_scaling_uses_maximum(self):
        scaled = normalize_generation_rewards(np.array([0.001, 0.004]))
        np.testing.assert_allclose(scaled, [0.25, 1.0])
        self.assertTrue(np.all((scaled >= 0.0) & (scaled <= 1.0)))
        self.assertEqual(float(np.max(scaled)), 1.0)

    def test_generation_reward_scaling_handles_no_gain(self):
        scaled = normalize_generation_rewards(np.zeros(2))
        np.testing.assert_array_equal(scaled, [0.0, 0.0])
        x = replicator_update(np.array([0.5, 0.5]), scaled, 0.35, 0.25, 0.10)
        self.assertAlmostEqual(float(np.sum(x)), 1.0)
        self.assertGreaterEqual(float(np.min(x)), 0.05)

    def test_generation_scaling_moves_more_than_legacy_scale(self):
        raw = np.array([0.001, 0.004])
        scaled = normalize_generation_rewards(raw)
        old = replicator_update(np.array([0.5, 0.5]), raw, 0.35, 0.25, 0.10)
        new = replicator_update(np.array([0.5, 0.5]), scaled, 0.35, 0.25, 0.10)
        self.assertGreater(abs(new[1] - 0.5), 50.0 * abs(old[1] - 0.5))

    def test_game_legacy_reproduces_parent_relative_mode(self):
        problem_a = make_continuous("rastrigin", 3)
        problem_b = make_continuous("rastrigin", 3)
        legacy = GeneticAlgorithm(population_size=8, evaluation_budget=40,
                                  seed=17, algorithm="game_legacy",
                                  v1_mode=True)
        explicit_old_scale = GeneticAlgorithm(
            population_size=8, evaluation_budget=40, seed=17,
            algorithm="game", reward_scaling="parent_relative",
            v1_mode=True)
        result_a = legacy.run(problem_a)
        result_b = explicit_old_scale.run(problem_b)
        self.assertEqual(result_a["best"], result_b["best"])
        self.assertEqual(result_a["reward_scaling"], "parent_relative")
        np.testing.assert_allclose(
            [row["p_0"] for row in result_a["history"]],
            [row["p_0"] for row in result_b["history"]])

    def test_payoffs_and_probabilities(self):
        matrix = payoff_matrix(np.array([0.2, 0.8]), congestion=0.25)
        self.assertTrue(np.all(matrix >= 0.0))
        self.assertTrue(np.all(matrix <= 1.0))
        x = replicator_update(np.array([0.5, 0.5]), np.array([0.2, 0.8]),
                              learning_rate=0.35, congestion=0.25,
                              probability_floor=0.10)
        self.assertTrue(np.all(x > 0.0))
        self.assertAlmostEqual(float(np.sum(x)), 1.0)
        self.assertGreaterEqual(float(np.min(x)), 0.05)
        self.assertGreater(x[1], x[0])

    def test_probability_floor_scales_as_mu_over_k(self):
        probabilities = replicator_update(
            np.full(5, 0.2), np.array([1.0, 0.0, 0.1, 0.5, 0.2]),
            50.0, 0.5, probability_floor=0.10)
        self.assertAlmostEqual(float(np.sum(probabilities)), 1.0)
        self.assertGreaterEqual(float(np.min(probabilities)), 0.02 - 1e-12)

    def test_k_general_payoff_bounds_and_formula(self):
        rewards = np.array([0.1, 0.4, 0.8, 0.2, 0.5])
        matrix = payoff_matrix(rewards, congestion=0.5)
        self.assertEqual(matrix.shape, (5, 5))
        self.assertTrue(np.all((matrix >= 0.0) & (matrix <= 1.0)))
        for i in range(5):
            for j in range(5):
                expected = (rewards[i] + 0.5 * (1 - int(i == j))) / 1.5
                self.assertAlmostEqual(matrix[i, j], expected)

    def test_equilibrium_water_filling_and_zero_congestion(self):
        x_star = equilibrium_distribution(np.array([0.2, 0.7, 0.4]), 0.5)
        np.testing.assert_allclose(x_star, [0.0, 0.8, 0.2], atol=1e-12)
        zero = equilibrium_distribution(np.array([0.2, 0.7, 0.7]), 0.0)
        np.testing.assert_allclose(zero, [0.0, 0.5, 0.5])

    def test_two_operator_equilibrium_matches_clipped_formula(self):
        rho = 0.4
        rewards = np.array([0.2, 0.5])
        expected_first = np.clip(0.5 + (rewards[0] - rewards[1])
                                 / (2.0 * rho), 0.0, 1.0)
        np.testing.assert_allclose(
            equilibrium_distribution(rewards, rho),
            [expected_first, 1.0 - expected_first])
        np.testing.assert_allclose(
            equilibrium_distribution(np.array([0.9, 0.1]), 0.25), [1.0, 0.0])

    def test_equilibrium_matches_numerical_replicator_fixed_point(self):
        rewards = np.array([0.2, 0.7, 0.4])
        rho = 0.5
        expected = equilibrium_distribution(rewards, rho)
        x = np.full(3, 1.0 / 3.0)
        for _ in range(6000):
            x = replicator_update(x, rewards, 0.5, rho, probability_floor=0.0)
        np.testing.assert_allclose(x, expected, atol=1e-7)

    def test_selector_interface_and_single_operator(self):
        info = {"rewards": np.array([0.1, 0.4, 0.2]),
                "used": np.array([1.0, 1.0, 1.0])}
        rng = np.random.default_rng(8)
        for selector in (FixedSelector(3), RouletteSelector(3),
                         GameSelector(3), SingleOperatorSelector(3, 1)):
            self.assertEqual(len(selector.probabilities()), 3)
            self.assertAlmostEqual(float(np.sum(selector.probabilities())), 1.0)
            selector.update(info)
            self.assertAlmostEqual(float(np.sum(selector.probabilities())), 1.0)
            self.assertIn(selector.choose(rng), range(3))
        single = SingleOperatorSelector(3, 2)
        self.assertEqual(single.choose(rng), 2)

    def test_fixed_budget_and_trace(self):
        problem = make_continuous("sphere", 3)
        solver = GeneticAlgorithm(population_size=8, evaluation_budget=37,
                                  seed=5, target=1e-3, algorithm="game")
        result = solver.run(problem)
        self.assertEqual(result["evaluations"], 37)
        self.assertEqual(result["history"][-1]["evaluations"], 37)
        for row in result["history"]:
            probabilities = [row["p_%d" % k] for k in range(5)]
            self.assertAlmostEqual(sum(probabilities), 1.0)
            self.assertTrue(all(value >= 0.02 for value in probabilities))

    def test_pre_mutation_credit_counts_extra_evaluations_without_budget_drift(self):
        problem = make_continuous("sphere", 3)
        for credit in ("parent1", "best_parent", "pre_mutation"):
            solver = GeneticAlgorithm(
                population_size=8, evaluation_budget=37, seed=51,
                credit=credit, update_every=5, algorithm="game")
            result = solver.run(problem)
            self.assertEqual(result["evaluations"], 37)
            self.assertEqual(result["pre_mutation_evaluations"],
                             0 if credit != "pre_mutation" else 15)
            self.assertEqual(result["initial_evaluations"]
                             + result["pre_mutation_evaluations"]
                             + result["offspring_evaluations"], 37)

    def test_nn_seeding_initial_budget_is_exact(self):
        problem = make_tsp(12, 23)
        result = GeneticAlgorithm(
            population_size=8, evaluation_budget=8, seed=29,
            nn_seeding=True, nn_fraction=1.0).run(problem)
        self.assertEqual(result["evaluations"], 8)
        self.assertEqual(result["nn_seeding"], 1)

    def test_credit_modes_measure_the_documented_reference(self):
        class CreditProbe:
            name = "credit_probe"
            kind = "continuous"
            dimension = 1

            def __init__(self):
                self.initial = iter((1.0, 0.5))

            def initialize(self, rng):
                return np.array([next(self.initial)])

            def evaluate(self, value):
                return float(value[0])

            def crossover(self, first, second, rng):
                return np.array([0.75])

            def mutate(self, child, operator, rng, pool="full"):
                return np.array([0.5])

        expected_rewards = {"parent1": 0.5, "best_parent": 0.0,
                            "pre_mutation": 1.0 / 3.0}
        for credit, expected_reward in expected_rewards.items():
            problem = CreditProbe()
            solver = GeneticAlgorithm(
                population_size=2, evaluation_budget=4, seed=3,
                selector=SingleOperatorSelector(5, 0), operator_pool="full",
                credit=credit, update_every=1)
            parent_indexes = iter((0, 1, 0, 1))
            solver._tournament = lambda _fitness, _rng, _size: next(parent_indexes)
            result = solver.run(problem)
            self.assertAlmostEqual(result["history"][-1]["r_0_raw"], expected_reward)
            self.assertEqual(result["evaluations"], 4)


class V1RegressionTests(unittest.TestCase):
    """The archived v1 game remains an exact deterministic regression target."""

    def test_v1_game_best_matches_archive_for_first_ten_seeds(self):
        results_path = ROOT / "results_v1" / "runs.csv"
        with results_path.open(newline="", encoding="utf-8") as stream:
            archived = {
                (row["problem"], int(row["seed"])): float(row["best"])
                for row in csv.DictReader(stream)
                if row["algorithm"] == "game"
                and 1001 <= int(row["seed"]) <= 1010
                and row["problem"] in ("rastrigin", "tsp20", "berlin52")
            }
        factories = {
            "rastrigin": lambda: make_continuous("rastrigin", 10),
            "tsp20": lambda: make_tsp(20, 20261123),
            "berlin52": make_tsplib_berlin52,
        }
        self.assertEqual(len(archived), 30)
        for (problem_name, seed), expected in sorted(archived.items()):
            problem = factories[problem_name]()
            result = GeneticAlgorithm(
                population_size=30, evaluation_budget=2400, seed=seed,
                target=problem.target, algorithm="game", learning_rate=0.35,
                congestion=0.25, probability_floor=0.10,
                reward_scaling="generation_max", v1_mode=True).run(problem)
            # TolÃ©rance de l'ordre de l'arrondi flottant : le rÃ©sultat dÃ©pend
            # de la version de NumPy Ã environ 1e-14 prÃ¨s (somme, cos).
            self.assertAlmostEqual(
                result["best"], expected,
                delta=1e-9 * max(1.0, abs(expected)),
                msg=str((problem_name, seed, expected, result["best"])))


if __name__ == "__main__":
    unittest.main()
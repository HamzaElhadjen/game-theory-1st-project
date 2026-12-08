"""Protocol and statistics checks for the v2 campaign scripts."""

import unittest
import csv
import gzip
import tempfile
from pathlib import Path

from experiments.v2_campaign import (
    TRAIN_INSTANCES, TRAIN_SEEDS, TEST_SEEDS, _parameter_configs, choose_tuning,
)
from experiments.v2_analysis import (aggregate_history_file, summarize,
                                     holm_adjust)
from experiments.report_tables import render_aggregate


class CampaignTests(unittest.TestCase):
    def test_report_aggregate_table_shows_rank_and_pairwise_counts(self):
        table = render_aggregate([
            {"budget_label": "2400", "method": "game", "wins": "52",
             "ties": "1", "losses": "31", "mean_rank": "3.625"},
            {"budget_label": "2400", "method": "fixed", "wins": "48",
             "ties": "1", "losses": "35", "mean_rank": "3.9583"},
        ])
        self.assertIn("Rang moyen (2 méthodes)", table)
        self.assertIn("Réplicateur", table)
        self.assertIn("GA fixe", table)
        self.assertIn("52", table)
        self.assertIn("3.62", table)

    def test_validation_grid_contains_requested_game_values(self):
        configs = [config for population in (10, 20, 30, 60)
                   for config in _parameter_configs("game", population)]
        self.assertEqual({config["eta"] for config in configs}, {0.35, 2.0, 5.0})
        self.assertEqual({config["rho"] for config in configs}, {0.0, 0.25, 0.5})
        self.assertEqual({config["mu"] for config in configs}, {0.05, 0.10, 0.20})
        self.assertTrue({5, 10, 20, 30, 60}.issubset(
            {config["update_every"] for config in configs}))
        self.assertTrue(set(TRAIN_SEEDS).isdisjoint(TEST_SEEDS))
        self.assertEqual(len(TRAIN_INSTANCES), 4)

    def test_tuning_freezes_matched_selector_settings(self):
        rows = []
        for instance in TRAIN_INSTANCES:
            family = "tsp" if instance.startswith("tsp") else "continuous"
            for method in ("fixed", "roulette", "game"):
                for population in (10, 20, 30, 60):
                    for config in _parameter_configs(method, population):
                        rows.append({
                            "instance": instance, "family": family,
                            "method": method,
                            "best": (population + config["eta"]
                                     + config["rho"] + config["mu"]),
                            "population_size": population,
                            "update_every": config["update_every"],
                            "eta": config["eta"], "rho": config["rho"],
                            "mu": config["mu"], "K": 5,
                            "operator_pool": "full", "credit": "best_parent",
                        })
            for operator in range(5):
                method = "single:%d" % operator
                for population in (10, 20, 30, 60):
                    config = _parameter_configs(method, population)[0]
                    rows.append({
                        "instance": instance, "family": family,
                        "method": method, "best": population + operator,
                        "population_size": population,
                        "update_every": config["update_every"],
                        "eta": config["eta"], "rho": config["rho"],
                        "mu": config["mu"], "K": 5,
                        "operator_pool": "full", "credit": "best_parent",
                    })
        chosen, detail = choose_tuning(rows)
        self.assertEqual(len(detail), 18)
        for family in ("continuous", "tsp"):
            settings = chosen["families"][family]
            self.assertEqual(settings["fixed"]["population"],
                             settings["roulette"]["population"])
            self.assertEqual(settings["roulette"]["population"],
                             settings["game"]["population"])
            self.assertEqual(settings["roulette"]["update_every"],
                             settings["game"]["update_every"])
            self.assertEqual(settings["roulette"]["mu"], settings["game"]["mu"])
            self.assertTrue(settings["single_best"]["method"].startswith("single:"))

    def test_summary_reports_median_iqr_ert_and_mean_time(self):
        rows = []
        for seed, best, success, hit in ((1, 2.0, 1, 8), (2, 4.0, 0, "nan"),
                                         (3, 6.0, 1, 10), (4, 8.0, 0, "nan")):
            rows.append({
                "instance": "sphere", "family": "continuous",
                "budget_label": "2400", "budget": 2400, "method": "game",
                "seed": seed, "best": best, "seconds": 0.5,
                "success": success, "success_5": "", "success_10": "",
                "success_20": "", "evals_to_target": hit,
                "evaluations": 2400,
            })
        result = summarize(rows)[0]
        self.assertEqual(result["best_median"], 5.0)
        self.assertEqual(result["best_iqr"], 3.0)
        self.assertEqual(result["ERT"], 2409.0)
        self.assertEqual(result["mean_evaluations_among_successes"], 9.0)
        self.assertEqual(result["seconds_mean"], 0.5)

    def test_holm_adjustment_is_monotone_in_sorted_order(self):
        adjusted = holm_adjust([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[2], 0.06)
        self.assertAlmostEqual(adjusted[1], 0.06)

    def test_generation_history_is_reduced_to_mean_std_median_and_iqr(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.csv.gz"
            fields = ["instance", "family", "method", "seed", "budget_label",
                      "budget", "generation", "evaluations", "best", "mean",
                      "improved_frac", "equilibrium_distance", "population_size",
                      "update_every", "eta", "rho", "mu", "K", "operator_pool",
                      "credit", "nn_seeding", "p_0", "eq_0", "use_0",
                      "r_0_raw", "p_1", "eq_1", "use_1", "r_1_raw"]
            with gzip.open(str(path), "wt", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for seed, best, probability in ((1, 2.0, 0.3), (2, 4.0, 0.7)):
                    writer.writerow({
                        "instance": "tiny", "family": "continuous", "method": "game",
                        "seed": seed, "budget_label": "quick", "budget": 10,
                        "generation": 1, "evaluations": 10, "best": best,
                        "mean": best + 1, "improved_frac": 0.5,
                        "equilibrium_distance": 0.1, "population_size": 2,
                        "update_every": 1, "eta": 0.35, "rho": 0.25, "mu": 0.1,
                        "K": 2, "operator_pool": "v1", "credit": "best_parent",
                        "nn_seeding": 0, "p_0": probability, "eq_0": 0.5,
                        "use_0": 0.5, "r_0_raw": 0.4,
                        "p_1": 1.0 - probability, "eq_1": 0.5,
                        "use_1": 0.5, "r_1_raw": 0.2,
                    })
            aggregate_history_file(path)
            with gzip.open(str(path), "rt", encoding="utf-8", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["n_runs"], "2")
            self.assertEqual(float(row["best_median"]), 3.0)
            self.assertEqual(float(row["best_std"]), 2 ** 0.5)
            self.assertEqual(float(row["best_q25"]), 2.5)
            self.assertEqual(float(row["best_q75"]), 3.5)
            self.assertEqual(float(row["p_0_median"]), 0.5)


if __name__ == "__main__":
    unittest.main()
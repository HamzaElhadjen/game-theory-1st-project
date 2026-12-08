"""Reproducible v2 tuning, benchmark, ablation, and sensitivity campaigns."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import make_baseline
from src.hybrid import make_hybrid
from src.problems import make_continuous, make_tsp, make_tsplib

RESULTS = ROOT / "results"
TRAIN_SEEDS = list(range(5001, 5011))
TEST_SEEDS = list(range(1001, 1031))
REFERENCE_SEEDS = list(range(9001, 9031))
TEST_INSTANCES = (
    "rastrigin10", "rastrigin30", "rosenbrock10", "rosenbrock30",
    "ackley10", "griewank10", "tsp20", "tsp50", "eil51", "berlin52",
    "st70", "kroA100",
)
TRAIN_INSTANCES = ("schwefel10", "sphere20", "tsp30", "tsp40")
CONTINUOUS_INSTANCES = frozenset((
    "rastrigin10", "rastrigin30", "rosenbrock10", "rosenbrock30",
    "ackley10", "griewank10", "schwefel10", "sphere20",
))
TSP_INSTANCES = frozenset((
    "tsp20", "tsp30", "tsp40", "tsp50", "eil51", "berlin52", "st70",
    "kroA100",
))
TSP_REFERENCE_INSTANCES = ("tsp20", "tsp50")
RUN_FIELDS = [
    "instance", "family", "method", "seed", "budget_label", "budget",
    "algorithm", "evaluations", "initial_evaluations",
    "pre_mutation_evaluations", "offspring_evaluations", "best",
    "mean_population", "success", "success_5", "success_10", "success_20",
    "target", "evals_to_target", "seconds", "population_size",
    "update_every", "eta", "rho", "mu", "K", "operator_pool", "credit",
    "nn_seeding", "nn_fraction", "reward_scaling", "operator_k",
    "ablation_stage", "sensitivity",
]
HISTORY_BASE_FIELDS = [
    "instance", "family", "method", "seed", "budget_label", "budget",
    "generation", "evaluations", "best", "mean", "improved_frac",
    "equilibrium_distance", "population_size", "update_every", "eta",
    "rho", "mu", "K", "operator_pool", "credit", "nn_seeding",
]


def instance_family(name: str) -> str:
    return "tsp" if name in TSP_INSTANCES else "continuous"


def build_problem(name: str):
    factories = {
        "rastrigin10": lambda: make_continuous("rastrigin", 10),
        "rastrigin30": lambda: make_continuous("rastrigin", 30),
        "rosenbrock10": lambda: make_continuous("rosenbrock", 10),
        "rosenbrock30": lambda: make_continuous("rosenbrock", 30),
        "ackley10": lambda: make_continuous("ackley", 10),
        "griewank10": lambda: make_continuous("griewank", 10),
        "schwefel10": lambda: make_continuous("schwefel", 10),
        "sphere20": lambda: make_continuous("sphere", 20),
        "tsp20": lambda: make_tsp(20, 20261123),
        "tsp30": lambda: make_tsp(30, 77730),
        "tsp40": lambda: make_tsp(40, 77740),
        "tsp50": lambda: make_tsp(50, 20261204),
        "eil51": lambda: make_tsplib("eil51"),
        "berlin52": lambda: make_tsplib("berlin52"),
        "st70": lambda: make_tsplib("st70"),
        "kroA100": lambda: make_tsplib("kroA100"),
    }
    try:
        return factories[name]()
    except KeyError:
        raise ValueError("Instance inconnue: " + name)


def scaled_large_budget(name: str) -> int:
    problem = build_problem(name)
    scale = (problem.dimension / 10.0 if problem.kind == "continuous"
             else problem.dimension / 20.0)
    return int(round(24000.0 * scale))


def test_target(name: str, problem, reference_targets: Optional[Dict[str, float]] = None):
    if problem.kind != "tsp":
        return float(problem.target)
    optimum = problem.optimum
    if optimum is None:
        if reference_targets is None or name not in reference_targets:
            return None
        optimum = float(reference_targets[name])
    return float(optimum) * 1.10


def _make_solver(problem, job: Dict[str, object]):
    method = str(job["method"])
    common = {
        "population_size": int(job["population"]),
        "evaluation_budget": int(job["budget"]),
        "seed": int(job["seed"]),
        "target": job.get("target"),
        "operator_pool": str(job["operator_pool"]),
        "credit": str(job["credit"]),
        "update_every": int(job["update_every"]),
        "nn_seeding": bool(job.get("nn_seeding", False)),
        "nn_fraction": float(job.get("nn_fraction", 0.10)),
    }
    k = int(job["K"])
    mu = float(job["mu"])
    if method == "game":
        return make_hybrid(
            n_operators=k, learning_rate=float(job["eta"]),
            congestion=float(job["rho"]), probability_floor=mu,
            reward_scaling=str(job.get("reward_scaling", "generation_max")),
            v1_mode=bool(job.get("v1_mode", False)), **common)
    if method.startswith("single:"):
        return make_baseline(method, n_operators=k, **common)
    return make_baseline(method, n_operators=k, probability_floor=mu, **common)


def run_one(job: Dict[str, object]):
    """Worker entry point; every stochastic run owns its seed and problem."""
    name = str(job["instance"])
    problem = build_problem(name)
    solver = _make_solver(problem, job)
    result = solver.run(problem)
    history = result.pop("history")
    if not bool(job.get("capture_history", True)):
        history = []
    target = job.get("target")
    best = float(result["best"])
    is_tsp = problem.kind == "tsp"
    optimum = (problem.optimum if problem.optimum is not None else
               job.get("reference_target"))
    if is_tsp and optimum is not None:
        rates = {rate: int(best <= float(optimum) * (1.0 + rate))
                 for rate in (0.05, 0.10, 0.20)}
        result["success"] = rates[0.10]
    else:
        rates = {rate: "" for rate in (0.05, 0.10, 0.20)}
    fields = {
        "instance": name, "family": instance_family(name),
        "method": str(job["method"]), "seed": int(job["seed"]),
        "budget_label": str(job.get("budget_label", "")),
        "budget": int(job["budget"]), "target": target,
        "success_5": rates[0.05], "success_10": rates[0.10],
        "success_20": rates[0.20], "population_size": int(job["population"]),
        "update_every": int(job["update_every"]), "eta": float(job["eta"]),
        "rho": float(job["rho"]), "mu": float(job["mu"]), "K": int(job["K"]),
        "operator_pool": str(job["operator_pool"]),
        "credit": str(job["credit"]),
        "nn_seeding": int(bool(job.get("nn_seeding", False))),
        "nn_fraction": float(job.get("nn_fraction", 0.10)),
        "reward_scaling": str(job.get("reward_scaling", "generation_max")),
        "operator_k": (int(job["method"].split(":", 1)[1])
                       if str(job["method"]).startswith("single:") else ""),
        "ablation_stage": str(job.get("ablation_stage", "")),
        "sensitivity": str(job.get("sensitivity", "")),
    }
    result.update(fields)
    for row in history:
        row.update({key: fields[key] for key in (
            "instance", "family", "method", "seed", "budget_label", "budget",
            "population_size", "update_every", "eta", "rho", "mu", "K",
            "operator_pool", "credit", "nn_seeding")})
    return result, history


def write_header(path: Path, fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore").writeheader()


def append_csv(path: Path, fields: List[str], rows: Iterable[Dict[str, object]]) -> None:
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writerows(rows)
        stream.flush()


def _history_fields(k: int) -> List[str]:
    fields = list(HISTORY_BASE_FIELDS)
    for index in range(k):
        fields.extend(("p_%d" % index, "use_%d" % index,
                       "r_%d_raw" % index, "eq_%d" % index))
    return fields


def append_gzip_history(path: Path, rows, k: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with gzip.open(str(path), "at", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_history_fields(k),
                                extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def run_jobs(jobs: List[Dict[str, object]], out_path: Path,
             history_path: Optional[Path], workers: int = 0,
             description: str = "runs", resume: bool = False) -> List[Dict[str, object]]:
    if not jobs:
        return []
    started = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume or not out_path.exists():
        write_header(out_path, RUN_FIELDS)
    if history_path is not None and not resume:
        if history_path.exists():
            history_path.unlink()
    if resume and out_path.exists():
        completed = set()
        for row in read_rows(out_path):
            completed.add(_resume_key(row, result=True))
        jobs = [job for job in jobs if _resume_key(job) not in completed]
    if not jobs:
        print("%s déjà terminé; aucun run à reprendre." % description, flush=True)
        return []
    worker_count = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    completed = []
    worker_jobs = [dict(job, capture_history=history_path is not None) for job in jobs]
    with ProcessPoolExecutor(max_workers=worker_count) as pool:
        for index, (result, history) in enumerate(
                pool.map(run_one, worker_jobs,
                         chunksize=max(1, len(jobs) // (worker_count * 8))),
                start=1):
            append_csv(out_path, RUN_FIELDS, [result])
            if history_path is not None:
                append_gzip_history(history_path, history, int(result["K"]))
            completed.append(result)
            if index == len(jobs) or index % 100 == 0:
                print("%s %d/%d" % (description, index, len(jobs)), flush=True)
    elapsed = time.perf_counter() - started
    manifest_path = RESULTS / "campaign_manifest.json"
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
    else:
        manifest = {"phase_runtime_seconds": {}}
    manifest.setdefault("phase_runtime_seconds", {})[description] = float(elapsed)
    manifest["total_recorded_phase_seconds"] = float(sum(
        manifest["phase_runtime_seconds"].values()))
    manifest["last_phase"] = description
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    return completed


def _resume_key(item: Dict[str, object], result: bool = False):
    """Stable configuration key so interrupted campaigns resume without repeats."""
    aliases = {
        "population": "population_size" if result else "population",
        "nn_seeding": "nn_seeding",
    }
    keys = ("instance", "method", "seed", "budget_label", "budget",
            "population", "update_every", "eta", "rho", "mu", "K",
            "operator_pool", "credit", "nn_seeding", "nn_fraction",
            "reward_scaling")
    values = []
    defaults = {"budget_label": "", "update_every": 10, "eta": 0.35,
                "rho": 0.25, "mu": 0.10, "K": 5,
                "operator_pool": "full", "credit": "best_parent",
                "nn_seeding": False, "nn_fraction": 0.10,
                "reward_scaling": "generation_max"}
    for key in keys:
        source = aliases.get(key, key)
        value = item.get(source, defaults.get(key))
        if key in ("seed", "budget", "population", "update_every", "K"):
            value = int(value)
        elif key in ("eta", "rho", "mu", "nn_fraction"):
            value = float(value)
        elif key == "nn_seeding":
            value = bool(int(value)) if isinstance(value, (str, int)) else bool(value)
        else:
            value = str(value)
        values.append(value)
    return tuple(values)


def _base_job(instance: str, method: str, seed: int, budget: int,
              config: Dict[str, object], budget_label: str = ""):
    values = {
        "instance": instance, "method": method, "seed": int(seed),
        "budget": int(budget), "budget_label": budget_label,
        "population": int(config.get("population", 30)),
        "update_every": int(config.get("update_every", 10)),
        "eta": float(config.get("eta", 0.35)),
        "rho": float(config.get("rho", 0.25)),
        "mu": float(config.get("mu", 0.10)),
        "K": int(config.get("K", 5)),
        "operator_pool": str(config.get("operator_pool", "full")),
        "credit": str(config.get("credit", "best_parent")),
        "reward_scaling": str(config.get("reward_scaling", "generation_max")),
        "nn_seeding": bool(config.get("nn_seeding", False)),
        "nn_fraction": float(config.get("nn_fraction", 0.10)),
        "v1_mode": bool(config.get("v1_mode", False)),
    }
    if config.get("target") is not None:
        values["target"] = config["target"]
    if config.get("reference_target") is not None:
        values["reference_target"] = config["reference_target"]
    return values


def _param_key(config: Dict[str, object]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def _parameter_configs(method: str, population: int):
    updates = sorted(set((5, 10, population)))
    common = {"population": population, "K": 5, "operator_pool": "full",
              "credit": "best_parent", "reward_scaling": "generation_max"}
    if method == "fixed":
        return [dict(common, update_every=population, eta=0.35, rho=0.25, mu=0.10)]
    if method == "roulette":
        return [dict(common, update_every=every, eta=0.35, rho=0.25, mu=mu)
                for every in updates for mu in (0.05, 0.10, 0.20)]
    if method == "game":
        return [dict(common, update_every=every, eta=eta, rho=rho, mu=mu)
                for every in updates for eta in (0.35, 2.0, 5.0)
                for rho in (0.0, 0.25, 0.5) for mu in (0.05, 0.10, 0.20)]
    if method.startswith("single:"):
        return [dict(common, update_every=population, eta=0.35, rho=0.25,
                     mu=0.10) for _ in (0,)]
    raise ValueError("Méthode inconnue: " + method)


def tuning_jobs():
    jobs = []
    for instance in TRAIN_INSTANCES:
        for method in ("fixed", "roulette", "game"):
            for population in (10, 20, 30, 60):
                for config in _parameter_configs(method, population):
                    for seed in TRAIN_SEEDS:
                        jobs.append(_base_job(instance, method, seed, 2400,
                                              config, "tuning"))
        for operator in range(5):
            method = "single:%d" % operator
            for population in (10, 20, 30, 60):
                config = _parameter_configs(method, population)[0]
                for seed in TRAIN_SEEDS:
                    jobs.append(_base_job(instance, method, seed, 2400,
                                          config, "tuning"))
    return jobs


def _rank_configurations(rows: List[Dict[str, object]]):
    """Mean within-instance rank of median best fitness for each config."""
    from scipy.stats import rankdata
    groups = {}
    for row in rows:
        key = (row["family"], row["method"], _param_key({
            "population": int(row["population_size"]),
            "update_every": int(row["update_every"]), "eta": float(row["eta"]),
            "rho": float(row["rho"]), "mu": float(row["mu"]),
            "K": int(row["K"]), "operator_pool": row["operator_pool"],
            "credit": row["credit"],
        }))
        groups.setdefault(key, {}).setdefault(row["instance"], []).append(float(row["best"]))
    scores = {}
    instances_by_family = {}
    for family, method, config_key in groups:
        instances_by_family.setdefault((family, method), set()).update(
            groups[(family, method, config_key)])
    ranks = {}
    for family_method, instances in instances_by_family.items():
        family, method = family_method
        relevant = [key for key in groups if key[:2] == family_method]
        rank_lists = {key: [] for key in relevant}
        per_instance = sorted(set().union(*[set(groups[key]) for key in relevant]))
        for instance in per_instance:
            present = [key for key in relevant if instance in groups[key]]
            medians = [float(np.median(groups[key][instance])) for key in present]
            values = rankdata(medians, method="average")
            for key, value in zip(present, values):
                rank_lists[key].append(float(value))
        for key, values in rank_lists.items():
            ranks[key] = float(np.mean(values)) if values else float("inf")
            scores[key] = {
                "mean_rank": ranks[key], "instances": len(values),
                "median_best_mean": float(np.mean([
                    np.median(groups[key][instance]) for instance in per_instance
                    if instance in groups[key]])),
            }
    return groups, scores


def _decode_config(config_key: str):
    return json.loads(config_key)


def choose_tuning(rows: List[Dict[str, object]]):
    groups, scores = _rank_configurations(rows)
    chosen = {"protocol": {
        "train_instances": list(TRAIN_INSTANCES), "train_seeds": TRAIN_SEEDS,
        "ranking": ("mean rank of per-instance median best fitness; common "
                    "population, update interval, and floor for selector comparisons"),
        "test_seeds": TEST_SEEDS,
    }, "families": {}}
    detail = []
    for family in ("continuous", "tsp"):
        candidates = {method: [] for method in ("fixed", "roulette", "game")}
        for key in scores:
            if key[0] in (family,) and key[1] in candidates:
                config = _decode_config(key[2])
                candidates[key[1]].append((scores[key]["mean_rank"], key, config))
        config_counts = {method: max(1, len(values))
                         for method, values in candidates.items()}

        def normalized_rank(method, item):
            rank = item[0]
            return ((rank - 1.0) / (config_counts[method] - 1.0)
                    if config_counts[method] > 1 else 0.0)

        joint = []
        populations = (10, 20, 30, 60)
        for population in populations:
            fixed_options = [item for item in candidates["fixed"]
                             if item[2]["population"] == population]
            if not fixed_options:
                continue
            fixed_item = min(fixed_options, key=lambda item: item[0])
            updates = sorted(set((5, 10, population)))
            for update in updates:
                for mu in (0.05, 0.10, 0.20):
                    game_options = [item for item in candidates["game"]
                                    if item[2]["population"] == population
                                    and item[2]["update_every"] == update
                                    and item[2]["mu"] == mu]
                    roulette_options = [item for item in candidates["roulette"]
                                        if item[2]["population"] == population
                                        and item[2]["update_every"] == update
                                        and item[2]["mu"] == mu]
                    if not game_options or not roulette_options:
                        continue
                    game_item = min(game_options, key=lambda item: item[0])
                    roulette_item = min(roulette_options, key=lambda item: item[0])
                    joint_score = float(np.mean((
                        normalized_rank("fixed", fixed_item),
                        normalized_rank("roulette", roulette_item),
                        normalized_rank("game", game_item))))
                    joint.append((joint_score, population, update, mu,
                                  fixed_item, roulette_item, game_item))
        if not joint:
            raise ValueError("Le jeu de tuning ne contient pas de configuration commune.")
        joint_score, population, update, mu, fixed_item, roulette_item, game_item = min(
            joint, key=lambda item: (item[0], item[1], item[2], item[3]))
        family_choices = {}
        for method, item in (("fixed", fixed_item), ("roulette", roulette_item),
                             ("game", game_item)):
            config = dict(item[2])
            # The fixed policy does not learn, but shares the adaptive run's
            # population and the stored floor for a matched experiment record.
            config["population"] = population
            config["update_every"] = update
            config["mu"] = mu
            family_choices[method] = dict(config,
                                          mean_tuning_rank=item[0],
                                          joint_tuning_rank=joint_score)

        # Choose the static operator and each operator's validation record from
        # a pooled, per-instance ranking. Test data never select the champion.
        single_keys = [key for key in groups if key[0] == family
                       and key[1].startswith("single:")]
        single_instances = sorted(set().union(*[
            set(groups[key]) for key in single_keys])) if single_keys else []
        single_rank_lists = {key: [] for key in single_keys}
        for instance in single_instances:
            present = [key for key in single_keys if instance in groups[key]]
            medians = [float(np.median(groups[key][instance])) for key in present]
            ranks = __import__("scipy.stats", fromlist=["rankdata"]).rankdata(
                medians, method="average")
            for key, rank in zip(present, ranks):
                single_rank_lists[key].append(float(rank))
        single_scores = {key: float(np.mean(values))
                         for key, values in single_rank_lists.items() if values}
        champion_key = min(single_scores, key=lambda key: single_scores[key])
        champion = champion_key[1]
        for operator in range(5):
            method = "single:%d" % operator
            options = [(scores[key]["mean_rank"], key)
                       for key in scores if key[0] == family and key[1] == method]
            _unused, best_key = min(options)
            config = _decode_config(best_key[2])
            config["population"] = population
            config["update_every"] = update
            family_choices[method] = dict(
                config, mean_tuning_rank=single_scores[best_key])
        family_choices["single_best"] = dict(
            family_choices[champion], method=champion,
            operator_k=int(champion.split(":", 1)[1]),
            mean_tuning_rank=single_scores[champion_key])

        selected_keys = {"fixed": fixed_item[1], "roulette": roulette_item[1],
                         "game": game_item[1]}
        selected_keys.update({"single:%d" % operator: min(
            (key for key in single_keys if key[1] == "single:%d" % operator),
            key=lambda key: scores[key]["mean_rank"])
                              for operator in range(5)})
        for method, config in family_choices.items():
            recorded_method = method
            selected_key = (champion_key if method == "single_best"
                            else selected_keys.get(method))
            detail.append({
                "family": family, "method": recorded_method, "chosen": 1,
                "mean_rank": config.get("mean_tuning_rank", float("nan")),
                "joint_rank": joint_score, "instances_ranked": len(single_instances)
                if method.startswith("single") else
                scores[selected_key]["instances"],
                **{key: value for key, value in config.items()
                   if key not in ("mean_tuning_rank", "joint_tuning_rank", "method")},
            })
        chosen["families"][family] = family_choices
    return chosen, detail


def run_tuning(workers: int = 0):
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = run_jobs(tuning_jobs(), RESULTS / "tuning_runs.csv",
                    None, workers, "tuning")
    chosen, detail = choose_tuning(rows)
    with (RESULTS / "chosen_params.json").open("w", encoding="utf-8") as stream:
        json.dump(chosen, stream, indent=2, ensure_ascii=False)
    fields = sorted({key for row in detail for key in row})
    write_header(RESULTS / "tuning_chosen.csv", fields)
    append_csv(RESULTS / "tuning_chosen.csv", fields, detail)
    print("Paramètres choisis et gelés dans results/chosen_params.json", flush=True)
    return chosen


def run_references(workers: int = 0):
    jobs = []
    for name in TSP_REFERENCE_INSTANCES:
        problem = build_problem(name)
        budget = 50000 if problem.dimension <= 20 else 100000
        for seed in REFERENCE_SEEDS:
            config = {"population": 60, "update_every": 10, "eta": 0.35,
                      "rho": 0.25, "mu": 0.10, "K": 5,
                      "operator_pool": "full", "credit": "best_parent"}
            job = _base_job(name, "fixed", seed, budget, config, "reference")
            job["target"] = None
            jobs.append(job)
    rows = run_jobs(jobs, RESULTS / "reference_runs.csv",
                    None, workers, "references")
    targets = {}
    for name in TSP_REFERENCE_INSTANCES:
        targets[name] = min(float(row["best"]) for row in rows
                            if row["instance"] == name)
    with (RESULTS / "reference_targets.json").open("w", encoding="utf-8") as stream:
        json.dump({"definition": "minimum best value in 30 fixed-GA reference runs",
                   "seeds": REFERENCE_SEEDS, "budget_by_instance": {
                       name: (50000 if build_problem(name).dimension <= 20 else 100000)
                       for name in TSP_REFERENCE_INSTANCES},
                   "targets": targets}, stream, indent=2, ensure_ascii=False)
    return targets


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_reference_targets():
    path = RESULTS / "reference_targets.json"
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)["targets"]


def _chosen_config(chosen, family, method):
    values = dict(chosen["families"][family][method])
    values.pop("mean_tuning_rank", None)
    values.pop("method", None)
    values.pop("operator_k", None)
    values["population"] = values.pop("population")
    return values


def test_jobs(chosen, reference_targets):
    jobs = []
    for name in TEST_INSTANCES:
        problem = build_problem(name)
        family = instance_family(name)
        target = test_target(name, problem, reference_targets)
        if problem.kind == "tsp" and problem.optimum is None:
            reference_value = reference_targets[name]
        else:
            reference_value = problem.optimum
        for budget_label, budget in (("2400", 2400),
                                     ("scaled_large", scaled_large_budget(name))):
            for method in ("fixed", "roulette", "game"):
                config = _chosen_config(chosen, family, method)
                job = _base_job(name, method, 1001, budget, config, budget_label)
                job["target"] = target
                job["reference_target"] = reference_value
                for seed in TEST_SEEDS:
                    job["seed"] = seed
                    jobs.append(dict(job))
            # All five static mutations are measured. Their population settings
            # were selected on the disjoint tuning set, one setting per operator.
            for operator in range(5):
                method = "single:%d" % operator
                config = _chosen_config(chosen, family, method)
                job = _base_job(name, method, 1001, budget, config, budget_label)
                job["target"] = target
                job["reference_target"] = reference_value
                for seed in TEST_SEEDS:
                    job["seed"] = seed
                    jobs.append(dict(job))
    return jobs


def run_test_campaign(chosen=None, reference_targets=None, workers: int = 0):
    if chosen is None:
        with (RESULTS / "chosen_params.json").open(encoding="utf-8") as stream:
            chosen = json.load(stream)
    if reference_targets is None:
        reference_targets = read_reference_targets()
    out_path = RESULTS / "test_runs.csv"
    history_path = (None if out_path.exists()
                    else RESULTS / "test_history.csv.gz")
    return run_jobs(test_jobs(chosen, reference_targets), out_path,
                    history_path, workers, "test", resume=True)


def regret_test_jobs(chosen=None, reference_targets=None):
    """Only the new method, on the existing held-out test design."""
    if chosen is None:
        with (RESULTS / "chosen_params.json").open(encoding="utf-8") as stream:
            chosen = json.load(stream)
    if reference_targets is None:
        reference_targets = read_reference_targets()
    return [dict(job, method="regret_matching")
            for job in test_jobs(chosen, reference_targets)
            if job["method"] == "game"]


def run_regret_campaign(chosen=None, reference_targets=None, workers: int = 0):
    return run_jobs(regret_test_jobs(chosen, reference_targets),
                    RESULTS / "regret_matching_runs.csv",
                    RESULTS / "regret_matching_history.csv.gz",
                    workers, "regret_matching", resume=True)


def population10_jobs(chosen=None, reference_targets=None):
    """Matched four-instance follow-up inspired by the partner's campaign."""
    if chosen is None:
        with (RESULTS / "chosen_params.json").open(encoding="utf-8") as stream:
            chosen = json.load(stream)
    if reference_targets is None:
        reference_targets = read_reference_targets()
    jobs = []
    for name in ("rastrigin10", "rosenbrock10", "tsp20", "berlin52"):
        problem = build_problem(name)
        family = instance_family(name)
        config = _chosen_config(chosen, family, "game")
        config["population"] = 10
        config["update_every"] = 10
        target = test_target(name, problem, reference_targets)
        reference_value = (problem.optimum if problem.optimum is not None else
                           reference_targets.get(name))
        for method in ("fixed", "roulette", "game", "regret_matching"):
            for seed in TEST_SEEDS:
                job = _base_job(name, method, seed, 2400, config, "2400")
                job["target"] = target
                job["reference_target"] = reference_value
                jobs.append(job)
    return jobs


def run_population10_campaign(chosen=None, reference_targets=None,
                              workers: int = 0):
    return run_jobs(population10_jobs(chosen, reference_targets),
                    RESULTS / "population10_runs.csv",
                    RESULTS / "population10_history.csv.gz",
                    workers, "population10", resume=True)


def ablation_jobs(reference_targets=None):
    stages = (
        ("v1", "v1", "parent1", "population", "v1", False),
        ("credit_fix", "v1", "best_parent", "population", "v1", False),
        ("update_every", "v1", "best_parent", 10, "v1", False),
        ("K5", "full", "best_parent", 10, "full", False),
        ("tsp_nn_seeding", "full", "best_parent", 10, "full", True),
    )
    jobs = []
    for name in TEST_INSTANCES:
        problem = build_problem(name)
        is_tsp = problem.kind == "tsp"
        target = test_target(name, problem, reference_targets)
        reference_value = problem.optimum if problem.optimum is not None else (
            reference_targets.get(name) if reference_targets else None)
        for stage, pool, credit, update, _marker, use_nn in stages:
            effective_pool = pool
            k = 2 if pool == "v1" else 5
            for method in ("fixed", "roulette", "game"):
                for seed in TEST_SEEDS:
                    if stage == "v1":
                        config = {"population": 30, "update_every": 30,
                                  "eta": 0.35, "rho": 0.25, "mu": 0.10,
                                  "K": 2, "operator_pool": "v1",
                                  "credit": "parent1", "v1_mode": True}
                    else:
                        update_every = (30 if update == "population" else int(update))
                        config = {"population": 30, "update_every": update_every,
                                  "eta": 0.35, "rho": 0.25, "mu": 0.10,
                                  "K": k, "operator_pool": effective_pool,
                                  "credit": credit, "v1_mode": False}
                    config["nn_seeding"] = bool(use_nn and is_tsp)
                    job = _base_job(name, method, seed, 2400, config, stage)
                    job.update({"target": target,
                                "reference_target": reference_value,
                                "ablation_stage": stage})
                    jobs.append(job)
    return jobs


def run_ablation(reference_targets=None, workers: int = 0):
    return run_jobs(ablation_jobs(reference_targets),
                    RESULTS / "ablation_runs.csv",
                    None, workers, "ablation")


def credit_ablation_jobs(reference_targets=None):
    jobs = []
    for name in TEST_INSTANCES:
        problem = build_problem(name)
        target = test_target(name, problem, reference_targets)
        reference_value = problem.optimum or (
            reference_targets.get(name) if reference_targets else None)
        for credit in ("parent1", "best_parent", "pre_mutation"):
            for method in ("roulette", "game"):
                config = {"population": 30, "update_every": 10, "eta": 0.35,
                          "rho": 0.25, "mu": 0.10, "K": 5,
                          "operator_pool": "full", "credit": credit}
                for seed in TEST_SEEDS:
                    job = _base_job(name, method, seed, 2400, config,
                                    "credit_ablation")
                    job["target"] = target
                    job["reference_target"] = reference_value
                    job["credit_mode"] = credit
                    jobs.append(job)
    return jobs


def run_credit_ablation(reference_targets=None, workers: int = 0):
    return run_jobs(credit_ablation_jobs(reference_targets),
                    RESULTS / "credit_ablation_runs.csv",
                    None, workers,
                    "credit ablation")


def sensitivity_jobs(chosen, reference_targets):
    jobs = []
    for name in ("rastrigin10", "tsp20"):
        problem = build_problem(name)
        family = instance_family(name)
        nominal = _chosen_config(chosen, family, "game")
        target = test_target(name, problem, reference_targets)
        reference_value = problem.optimum or reference_targets.get(name)
        cells = []
        for eta in (0.35, 2.0, 5.0, 10.0):
            values = dict(nominal, sensitivity="eta", eta=eta)
            cells.append(values)
        for rho in (0.0, 0.25, 0.5):
            cells.append(dict(nominal, sensitivity="rho", rho=rho))
        for mu in (0.05, 0.10, 0.20):
            cells.append(dict(nominal, sensitivity="mu", mu=mu))
        for update in sorted(set((5, 10, int(nominal["population"])) )):
            cells.append(dict(nominal, sensitivity="update_every",
                              update_every=update))
        for population in (10, 20, 30, 60):
            cells.append(dict(nominal, sensitivity="population",
                              population=population))
        for k, pool in ((2, "v1"), (5, "full")):
            cells.append(dict(nominal, sensitivity="K", K=k,
                              operator_pool=pool))
        for config in cells:
            label = str(config.pop("sensitivity"))
            config["target"] = target
            config["reference_target"] = reference_value
            for seed in TEST_SEEDS:
                job = _base_job(name, "game", seed, 2400, config, "sensitivity")
                job["sensitivity"] = label
                job["target"] = target
                job["reference_target"] = reference_value
                jobs.append(job)
    return jobs


def run_sensitivity(chosen=None, reference_targets=None, workers: int = 0):
    if chosen is None:
        with (RESULTS / "chosen_params.json").open(encoding="utf-8") as stream:
            chosen = json.load(stream)
    if reference_targets is None:
        reference_targets = read_reference_targets()
    return run_jobs(sensitivity_jobs(chosen, reference_targets),
                    RESULTS / "sensitivity_runs.csv",
                    None, workers,
                    "sensitivity")


def quick(workers: int = 1):
    quick_dir = RESULTS / "quick"
    quick_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in ("rastrigin10", "tsp20"):
        problem = build_problem(name)
        config = {"population": 12, "update_every": 5, "eta": 0.35,
                  "rho": 0.25, "mu": 0.10, "K": 5,
                  "operator_pool": "full", "credit": "best_parent"}
        for method in ("fixed", "roulette", "game"):
            for seed in (11, 22, 33):
                job = _base_job(name, method, seed, 240, config, "quick")
                job["target"] = test_target(name, problem, {})
                jobs.append(job)
    rows = run_jobs(jobs, quick_dir / "runs.csv",
                    quick_dir / "history.csv.gz", workers, "quick")
    from experiments.v2_analysis import analyze_campaign
    analyze_campaign(quick_dir, rows=rows, histories=quick_dir / "history.csv.gz")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "quick", "tune", "reference",
                                              "test", "regret", "population10",
                                              "ablation", "sensitivity",
                                              "credit-ablation", "analyze"), default="all")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.phase == "quick":
        quick(args.workers or 1)
        return
    chosen = None
    references = None
    if args.phase in ("all", "tune"):
        chosen = run_tuning(args.workers)
    if args.phase in ("all", "reference"):
        references = run_references(args.workers)
    if args.phase in ("all", "test"):
        if chosen is None:
            with (RESULTS / "chosen_params.json").open(encoding="utf-8") as stream:
                chosen = json.load(stream)
        if references is None:
            references = read_reference_targets()
        run_test_campaign(chosen, references, args.workers)
        run_regret_campaign(chosen, references, args.workers)
    if args.phase == "regret":
        run_regret_campaign(workers=args.workers)
    if args.phase in ("all", "population10"):
        if chosen is None:
            with (RESULTS / "chosen_params.json").open(encoding="utf-8") as stream:
                chosen = json.load(stream)
        references = references or read_reference_targets()
        run_population10_campaign(chosen, references, args.workers)
    if args.phase in ("all", "ablation"):
        references = references or read_reference_targets()
        run_ablation(references, args.workers)
    if args.phase in ("all", "credit-ablation"):
        references = references or read_reference_targets()
        run_credit_ablation(references, args.workers)
    if args.phase in ("all", "sensitivity"):
        if chosen is None:
            with (RESULTS / "chosen_params.json").open(encoding="utf-8") as stream:
                chosen = json.load(stream)
        references = references or read_reference_targets()
        run_sensitivity(chosen, references, args.workers)
    if args.phase in ("all", "analyze"):
        from experiments.v2_analysis import analyze_campaign
        analyze_campaign(RESULTS)
    print("Phase %s terminée." % args.phase, flush=True)


if __name__ == "__main__":
    main()

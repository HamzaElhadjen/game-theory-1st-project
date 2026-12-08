"""Summaries, paired statistics, and publication figures for v2 CSV data."""

from __future__ import annotations

import csv
import gzip
import json
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyparsing import Optional


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({field for row in rows for field in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def holm_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["instance"], row["budget_label"], row["method"])].append(row)
    summary = []
    for (instance, budget_label, method), items in sorted(groups.items()):
        values = np.asarray([float(row["best"]) for row in items])
        times = np.asarray([float(row["seconds"]) for row in items])
        successes = np.asarray([int(float(row["success"])) for row in items])
        hits = np.asarray([float(row["evals_to_target"]) for row in items
                           if row["evals_to_target"] not in ("", "nan", "NaN")
                           and np.isfinite(float(row["evals_to_target"]))])
        n_success = int(np.sum(successes))
        # ERT (Hansen et al.) : évaluations consommées jusqu'au premier succès
        # pour les runs réussis, budget complet pour les runs en échec, le tout
        # divisé par le nombre de succès.
        eval_count = 0.0
        for row in items:
            used = float(int(row["evaluations"]))
            if int(float(row["success"])):
                raw_hit = row["evals_to_target"]
                hit = (float(raw_hit)
                       if raw_hit not in ("", "nan", "NaN") else float("nan"))
                eval_count += hit if np.isfinite(hit) else used
            else:
                eval_count += used
        record = {
            "instance": instance, "family": items[0]["family"],
            "budget_label": budget_label, "budget": int(items[0]["budget"]),
            "method": method, "n": len(items),
            "best_min": float(np.min(values)), "best_mean": float(np.mean(values)),
            "best_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "best_median": float(np.median(values)),
            "best_q25": float(np.quantile(values, 0.25)),
            "best_q75": float(np.quantile(values, 0.75)),
            "best_iqr": float(np.quantile(values, 0.75)
                               - np.quantile(values, 0.25)),
            "successes": n_success, "success_rate": float(np.mean(successes)),
            "ERT": float(eval_count / n_success) if n_success else float("nan"),
            "mean_evaluations_among_successes": (
                float(np.mean(hits)) if len(hits) else float("nan")),
            "seconds_mean": float(np.mean(times)),
            "seconds_median": float(np.median(times)),
            "success_5": (sum(int(float(row["success_5"])) for row in items
                              if row["success_5"] not in ("", "nan"))
                          if items[0]["success_5"] not in ("", "nan") else ""),
            "success_10": (sum(int(float(row["success_10"])) for row in items
                               if row["success_10"] not in ("", "nan"))
                           if items[0]["success_10"] not in ("", "nan") else ""),
            "success_20": (sum(int(float(row["success_20"])) for row in items
                               if row["success_20"] not in ("", "nan"))
                           if items[0]["success_20"] not in ("", "nan") else ""),
        }
        summary.append(record)
    return summary


def _paired_effect(game, baseline, rng):
    game = np.asarray(game, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    differences = game - baseline
    # A12 is oriented so values above 0.5 favor the game for minimization.
    better = sum(float(x < y) for x in game for y in baseline)
    tied = sum(float(x == y) for x in game for y in baseline)
    a12 = (better + 0.5 * tied) / float(len(game) * len(baseline))
    sample = rng.choice(differences, size=(2500, len(differences)), replace=True)
    medians = np.median(sample, axis=1)
    return float(a12), float(np.median(differences)), (
        float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975)))


def paired_statistics(rows, chosen_path: Path):
    from scipy.stats import binomtest, wilcoxon
    try:
        chosen = json.loads(chosen_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        chosen = {"families": {}}
    by_key = {(row["instance"], row["budget_label"], row["method"],
               int(row["seed"])): row for row in rows}
    pairs = []
    rng = np.random.default_rng(113)
    comparisons = [(method, baseline)
                   for method in ("game", "regret_matching")
                   for baseline in ("fixed", "roulette", "single_best")]
    comparisons.append(("game", "regret_matching"))
    for instance in sorted({row["instance"] for row in rows}):
        family = "tsp" if rows and instance.lower().startswith(("tsp", "eil", "berlin", "st", "kro")) else "continuous"
        selected_single = (chosen.get("families", {}).get(family, {})
                           .get("single_best", {}).get("method"))
        for budget_label in sorted({row["budget_label"] for row in rows}):
            for method_a, baseline in comparisons:
                method_b = selected_single if baseline == "single_best" else baseline
                if method_b is None:
                    continue
                seeds = sorted(seed for problem, budget, alg, seed in by_key
                               if problem == instance and budget == budget_label
                               and alg == method_a
                               and (instance, budget_label, method_b, seed) in by_key)
                if not seeds:
                    continue
                first_rows = [by_key[(instance, budget_label, method_a, seed)]
                              for seed in seeds]
                second_rows = [by_key[(instance, budget_label, method_b, seed)]
                            for seed in seeds]
                first = [float(row["best"]) for row in first_rows]
                second = [float(row["best"]) for row in second_rows]
                differences = np.asarray(first) - np.asarray(second)
                if np.allclose(differences, 0.0):
                    stat, p_value = 0.0, 1.0
                else:
                    test = wilcoxon(first, second, alternative="two-sided",
                                    zero_method="pratt", method="auto")
                    stat, p_value = float(test.statistic), float(test.pvalue)
                a12, median_diff, ci = _paired_effect(first, second, rng)
                discord_game = discord_ref = 0
                for left, right in zip(first_rows, second_rows):
                    left_success = int(float(left["success"]))
                    right_success = int(float(right["success"]))
                    discord_game += int(left_success == 1 and right_success == 0)
                    discord_ref += int(left_success == 0 and right_success == 1)
                discordant = discord_game + discord_ref
                p_success = (float(binomtest(min(discord_game, discord_ref),
                                             discordant, 0.5,
                                             alternative="two-sided").pvalue)
                             if discordant else 1.0)
                pairs.append({
                    "instance": instance, "budget_label": budget_label,
                    "comparison": method_a + "_vs_" + baseline,
                    "method_a": method_a, "method_b": method_b,
                    "reference_method": method_b, "n_pairs": len(seeds),
                    "wilcoxon_statistic": stat, "p_raw": p_value,
                    "median_paired_difference_a_minus_b": median_diff,
                    "median_difference_ci95_low": ci[0],
                    "median_difference_ci95_high": ci[1],
                    "A12_a_better": a12,
                    "success_discord_game_only": discord_game,
                    "success_discord_reference_only": discord_ref,
                    "p_success_exact": p_success,
                })
    if pairs:
        p_adjusted = holm_adjust([float(row["p_raw"]) for row in pairs])
        success_adjusted = holm_adjust([float(row["p_success_exact"]) for row in pairs])
        for row, adjusted, success_adjusted_value in zip(
                pairs, p_adjusted, success_adjusted):
            row["p_holm_full_family"] = float(adjusted)
            row["p_success_holm_full_family"] = float(success_adjusted_value)
            row["significant_holm_0_05"] = int(adjusted < 0.05)
            if row["method_a"] == "game":
                row["median_paired_difference_game_minus_reference"] = row[
                    "median_paired_difference_a_minus_b"]
                row["A12_game_better"] = row["A12_a_better"]
    return pairs


def aggregate_view(rows):
    from scipy.stats import rankdata
    groups = defaultdict(list)
    for row in rows:
        if row["method"] in ("fixed", "roulette", "game", "regret_matching") or row["method"].startswith("single:"):
            groups[(row["instance"], row["budget_label"])].append(row)
    rank_rows = []
    pair_rows = []
    win_tie_loss = defaultdict(lambda: [0, 0, 0])
    ranks_by_method = defaultdict(list)
    for (instance, budget_label), items in sorted(groups.items()):
        by_method = {row["method"]: row for row in items}
        values = [float(row["best_median"]) for row in items]
        ranks = rankdata(values, method="average")
        for row, rank in zip(items, ranks):
            ranks_by_method[(budget_label, row["method"])].append(float(rank))
        methods = sorted(by_method)
        for index, left_method in enumerate(methods):
            for right_method in methods[index + 1:]:
                left = float(by_method[left_method]["best_median"])
                right = float(by_method[right_method]["best_median"])
                if np.isclose(left, right, rtol=0.0, atol=1e-12):
                    outcome = "tie"
                    win_tie_loss[(budget_label, left_method)][1] += 1
                    win_tie_loss[(budget_label, right_method)][1] += 1
                elif left < right:
                    outcome = "left_win"
                    win_tie_loss[(budget_label, left_method)][0] += 1
                    win_tie_loss[(budget_label, right_method)][2] += 1
                else:
                    outcome = "right_win"
                    win_tie_loss[(budget_label, left_method)][2] += 1
                    win_tie_loss[(budget_label, right_method)][0] += 1
                pair_rows.append({"instance": instance, "budget_label": budget_label,
                                  "left_method": left_method,
                                  "right_method": right_method,
                                  "outcome_lower_median": outcome,
                                  "left_median": left, "right_median": right})
    for (budget_label, method), outcomes in sorted(win_tie_loss.items()):
        ranks = ranks_by_method[(budget_label, method)]
        rank_rows.append({"budget_label": budget_label, "method": method,
                          "wins": outcomes[0], "ties": outcomes[1],
                          "losses": outcomes[2],
                          "mean_rank": float(np.mean(ranks)) if ranks else float("nan"),
                          "instances_ranked": len(ranks)})
    return rank_rows, pair_rows


def ablation_statistics(path: Path, credit: bool = False):
    from scipy.stats import wilcoxon
    rows = read_rows(path)
    by_key = {}
    for row in rows:
        if credit:
            key = (row["instance"], row["method"], row["credit"], int(row["seed"]))
        else:
            key = (row["instance"], row["ablation_stage"], row["method"],
                   int(row["seed"]))
        by_key[key] = row
    output = []
    rng = np.random.default_rng(515)
    if credit:
        comparisons = (("parent1", "best_parent"),
                       ("pre_mutation", "best_parent"))
        for instance in sorted({row["instance"] for row in rows}):
            for method in ("roulette", "game"):
                for left_credit, right_credit in comparisons:
                    seeds = sorted(seed for inst, alg, credit_name, seed in by_key
                                   if inst == instance and alg == method
                                   and credit_name == left_credit
                                   and (instance, method, right_credit, seed) in by_key)
                    if not seeds:
                        continue
                    left = [float(by_key[(instance, method, left_credit, seed)]["best"])
                            for seed in seeds]
                    right = [float(by_key[(instance, method, right_credit, seed)]["best"])
                             for seed in seeds]
                    differences = np.asarray(left) - np.asarray(right)
                    test = (wilcoxon(left, right, zero_method="pratt", method="auto")
                            if np.any(~np.isclose(differences, 0.0)) else None)
                    _a12, median, ci = _paired_effect(left, right, rng)
                    output.append({
                        "instance": instance, "method": method,
                        "comparison": left_credit + "_vs_" + right_credit,
                        "n_pairs": len(seeds), "median_difference": median,
                        "median_difference_ci95_low": ci[0],
                        "median_difference_ci95_high": ci[1],
                        "p_raw": float(test.pvalue) if test else 1.0,
                    })
    else:
        stages = sorted({row["ablation_stage"] for row in rows})
        for stage in stages:
            for instance in sorted({row["instance"] for row in rows
                                    if row["ablation_stage"] == stage}):
                for baseline in ("fixed", "roulette"):
                    seeds = sorted(seed for inst, stg, method, seed in by_key
                                   if inst == instance and stg == stage and method == "game"
                                   and (instance, stage, baseline, seed) in by_key)
                    if not seeds:
                        continue
                    game = [float(by_key[(instance, stage, "game", seed)]["best"])
                            for seed in seeds]
                    reference = [float(by_key[(instance, stage, baseline, seed)]["best"])
                                 for seed in seeds]
                    differences = np.asarray(game) - np.asarray(reference)
                    test = (wilcoxon(game, reference, zero_method="pratt", method="auto")
                            if np.any(~np.isclose(differences, 0.0)) else None)
                    _a12, median, ci = _paired_effect(game, reference, rng)
                    output.append({
                        "instance": instance, "stage": stage,
                        "comparison": "game_vs_" + baseline,
                        "n_pairs": len(seeds), "median_difference": median,
                        "median_difference_ci95_low": ci[0],
                        "median_difference_ci95_high": ci[1],
                        "p_raw": float(test.pvalue) if test else 1.0,
                    })
    if output:
        adjusted = holm_adjust([float(row["p_raw"]) for row in output])
        for row, p_value in zip(output, adjusted):
            row["p_holm_full_family"] = float(p_value)
    return output


def aggregate_history_file(path: Path):
    """Replace per-seed generation traces with robust per-generation summaries."""
    path = Path(path)
    if not path.exists():
        return path
    with gzip.open(str(path), "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        first = next(reader, None)
    if first is None or "best_mean" in first:
        return path

    temporary = path.with_name(path.stem + ".aggregate.tmp.gz")
    metric_names = ["best", "mean", "improved_frac", "equilibrium_distance"]
    for k in range(5):
        metric_names.extend(("p_%d" % k, "use_%d" % k,
                             "r_%d_raw" % k, "eq_%d" % k))
    static_fields = [
        "instance", "family", "method", "budget_label", "budget",
        "generation", "evaluations", "n_runs", "population_size",
        "update_every", "eta", "rho", "mu", "K", "operator_pool",
        "credit", "nn_seeding",
    ]
    fields = list(static_fields)
    for metric in metric_names:
        fields.extend(metric + suffix for suffix in
                      ("_mean", "_std", "_median", "_q25", "_q75"))

    def flush(writer, meta, accum, seed_set):
        if meta is None:
            return
        for evaluation in sorted(accum):
            base = dict((key, meta.get(key, "")) for key in static_fields)
            base["n_runs"] = len(seed_set)
            base["evaluations"] = int(evaluation)
            generation_values = accum[evaluation].get("__generation__", [])
            if generation_values:
                base["generation"] = int(round(float(np.mean(generation_values))))
            values_at_point = accum[evaluation]
            for metric in metric_names:
                values = np.asarray(values_at_point.get(metric, []), dtype=float)
                values = values[np.isfinite(values)]
                if len(values):
                    stats = (float(np.mean(values)),
                             float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                             float(np.median(values)), float(np.quantile(values, 0.25)),
                             float(np.quantile(values, 0.75)))
                else:
                    stats = (float("nan"),) * 5
                for suffix, value in zip(("_mean", "_std", "_median", "_q25", "_q75"), stats):
                    base[metric + suffix] = value
            writer.writerow(base)

    with gzip.open(str(temporary), "wt", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        current_group = None
        meta = None
        accum = {}
        seed_set = set()
        with gzip.open(str(path), "rt", encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                group_key = (row["instance"], row["budget_label"], row["method"])
                if group_key != current_group:
                    if current_group is not None:
                        flush(writer, meta, accum, seed_set)
                    current_group = group_key
                    meta = row
                    accum = defaultdict(lambda: defaultdict(list))
                    seed_set = set()
                seed_set.add(row["seed"])
                evaluation = int(row["evaluations"])
                accum[evaluation]["__generation__"].append(
                    int(row.get("generation") or 0))
                for metric in metric_names:
                    value = row.get(metric, "")
                    if value in ("", "nan", "NaN"):
                        continue
                    parsed = float(value)
                    if np.isfinite(parsed):
                        accum[evaluation][metric].append(parsed)
            if current_group is not None:
                flush(writer, meta, accum, seed_set)
    temporary.replace(path)
    return path


def repair_aggregated_history_file(path: Path):
    """Restore evaluation coordinates lost by older v2 history aggregation."""
    path = Path(path)
    if not path.exists():
        return path
    temporary = path.with_name(path.stem + ".repair.tmp.gz")
    changed = False
    with gzip.open(str(path), "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        first = next(reader, None)
        if first is None or "best_mean" not in fields:
            return path
        with gzip.open(str(temporary), "wt", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            group_key = None
            group = []

            def flush_group(rows):
                nonlocal changed
                if not rows:
                    return
                evaluations = {int(row["evaluations"]) for row in rows}
                generations = {int(row["generation"]) for row in rows}
                population = int(rows[0]["population_size"])
                budget = int(rows[0]["budget"])
                expected_points = (budget + population - 1) // population
                if (len(rows) == expected_points and len(evaluations) == 1
                        and len(generations) == 1):
                    for index, row in enumerate(rows):
                        row["evaluations"] = min((index + 1) * population, budget)
                        row["generation"] = index
                    changed = True
                writer.writerows(rows)

            current_rows = [first]
            group_key = (first["instance"], first["budget_label"], first["method"])
            for row in reader:
                key = (row["instance"], row["budget_label"], row["method"])
                if key != group_key:
                    flush_group(current_rows)
                    current_rows = []
                    group_key = key
                current_rows.append(row)
            flush_group(current_rows)
    if changed:
        temporary.replace(path)
    else:
        temporary.unlink(missing_ok=True)
    return path


def _load_history(path: Path, chosen_path: Path):
    try:
        chosen = json.loads(chosen_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        chosen = {"families": {}}
    best_single = {
        family: data.get("single_best", {}).get("method")
        for family, data in chosen.get("families", {}).items()
    }
    series = defaultdict(list)
    if not path.exists():
        return series
    aggregate_history_file(path)
    with gzip.open(str(path), "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            instance = row["instance"].lower()
            family = ("tsp" if instance.startswith(
                ("tsp", "eil", "berlin", "st", "kro")) else "continuous")
            selected_single = best_single.get(family)
            if method not in ("fixed", "roulette", "game", "regret_matching") and method != selected_single:
                continue
            label = "single_best" if method == selected_single else method
            key = (row["instance"], row["budget_label"], label)
            series[key].append(row)
    for trajectory in series.values():
        trajectory.sort(key=lambda item: int(item["evaluations"]))
    return series


def _interpolate_aggregate(rows, metric: str, statistic: str, budget: int,
                           points: int = 160):
    x = np.asarray([int(row["evaluations"]) for row in rows], dtype=float)
    column = metric + "_" + statistic
    y = np.asarray([float(row[column]) for row in rows], dtype=float)
    valid = np.isfinite(y)
    grid = np.linspace(0.0, float(budget), points)
    if np.sum(valid) == 0:
        return grid, np.full_like(grid, np.nan)
    if np.sum(valid) == 1:
        return grid, np.full_like(grid, y[valid][0])
    return grid, np.interp(grid, x[valid], y[valid])


def make_figures(result_dir: Path, rows, history_path: Path, chosen_path: Path):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())
                                               / "projet1-finale2-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = _load_history(history_path, chosen_path)
    colors = {"fixed": "#4C78A8", "roulette": "#F58518",
              "game": "#54A24B", "regret_matching": "#E45756",
              "single_best": "#B279A2"}
    instances = sorted({key[0] for key in series})
    budgets = sorted({key[1] for key in series})
    for instance in instances:
        for budget_label in budgets:
            grouped = {method: series.get((instance, budget_label, method), {})
                       for method in colors}
            grouped = {key: value for key, value in grouped.items() if value}
            if not grouped:
                continue
            budget = max(int(row["evaluations"]) for method in grouped.values()
                         for row in method)
            fig, ax = plt.subplots(figsize=(7.6, 4.8))
            for method, trajectory in grouped.items():
                x, mean = _interpolate_aggregate(trajectory, "best", "mean", budget)
                _x, std = _interpolate_aggregate(trajectory, "best", "std", budget)
                _x, median = _interpolate_aggregate(trajectory, "best", "median", budget)
                _x, q25 = _interpolate_aggregate(trajectory, "best", "q25", budget)
                _x, q75 = _interpolate_aggregate(trajectory, "best", "q75", budget)
                color = colors[method]
                ax.plot(x, mean, color=color, label=method + " mean")
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12)
                ax.plot(x, median, color=color, linestyle="--", label=method + " median")
                ax.fill_between(x, q25, q75, color=color, alpha=0.08)
            ax.set(title="Convergence — %s, budget %s" % (instance, budget_label),
                   xlabel="Évaluations de la fonction objectif",
                   ylabel="Meilleure valeur (moyenne/std et médiane/IQR)")
            ax.grid(alpha=0.25)
            ax.legend(ncol=2, fontsize=8)
            fig.tight_layout()
            fig.savefig(result_dir / ("convergence_%s_%s.png" % (instance, budget_label)),
                        dpi=150)
            plt.close(fig)

    # Strategy and equilibrium trajectories on one continuous and one TSP case.
    for instance in ("rastrigin10", "tsp20"):
        trajectories = series.get((instance, "2400", "game"), [])
        if not trajectories:
            continue
        k = int(trajectories[0]["K"])
        x, _unused = _interpolate_aggregate(trajectories, "best", "mean", 2400)
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        cmap = plt.get_cmap("tab10")
        for index in range(k):
            color = cmap(index)
            for prefix, linestyle, label in (("p", "-", "x"),
                                             ("eq", ":", "x*")):
                metric = "%s_%d" % (prefix, index)
                _x, mean = _interpolate_aggregate(trajectories, metric, "mean", 2400)
                _x, std = _interpolate_aggregate(trajectories, metric, "std", 2400)
                ax.plot(x, mean, color=color, linestyle=linestyle,
                        label="%s op %d" % (label, index))
                if prefix == "p":
                    ax.fill_between(x, np.maximum(0.0, mean - std),
                                    np.minimum(1.0, mean + std), color=color, alpha=0.10)
        ax.set(title="Fréquences x_t et équilibre x* — " + instance,
               xlabel="Évaluations", ylabel="Probabilité")
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(result_dir / ("equilibrium_%s.png" % instance), dpi=150)
        plt.close(fig)

        _x, distance_mean = _interpolate_aggregate(
            trajectories, "equilibrium_distance", "mean", 2400)
        _x, distance_std = _interpolate_aggregate(
            trajectories, "equilibrium_distance", "std", 2400)
        fig, ax = plt.subplots(figsize=(7.4, 4.5))
        ax.plot(x, distance_mean, color="#4C78A8")
        ax.fill_between(x, np.maximum(0.0, distance_mean - distance_std),
                        distance_mean + distance_std, color="#4C78A8", alpha=0.18)
        ax.set(title="Distance à l'équilibre x* — " + instance,
               xlabel="Évaluations", ylabel="||x_t - x*||_2")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(result_dir / ("equilibrium_distance_%s.png" % instance), dpi=150)
        plt.close(fig)

    # A direct distribution view at the comparable 2,400-evaluation budget.
    primary = [row for row in rows if row["budget_label"] == "2400"
               and row["method"] in ("fixed", "roulette", "game", "regret_matching")]
    problem_names = sorted({row["instance"] for row in primary})
    if primary:
        fig, axes = plt.subplots(3, 4, figsize=(16, 10), squeeze=False)
        for ax, instance in zip(axes.flat, problem_names):
            data, labels = [], []
            for method in ("fixed", "roulette", "game", "regret_matching"):
                values = [float(row["best"]) for row in primary
                          if row["instance"] == instance and row["method"] == method]
                if values:
                    data.append(np.log1p(values))
                    labels.append(method)
            version = tuple(int(part) for part in matplotlib.__version__.split(".")[:2])
            label_argument = ({"tick_labels": labels} if version >= (3, 9)
                              else {"labels": labels})
            ax.boxplot(data, showfliers=False, **label_argument)
            ax.set_title(instance)
            ax.set_ylabel("log(1 + meilleure valeur)")
            ax.grid(axis="y", alpha=0.25)
        for ax in axes.flat[len(problem_names):]:
            ax.set_visible(False)
        fig.tight_layout()
        fig.savefig(result_dir / "test_boxplots.png", dpi=150)
        plt.close(fig)

    # Regret-matching probabilities are strategy frequencies, not a game
    # equilibrium; plot them separately to avoid implying otherwise.
    for instance in ("rastrigin10", "tsp20"):
        trajectories = series.get((instance, "2400", "regret_matching"), [])
        if not trajectories:
            continue
        k = int(trajectories[0]["K"])
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        x, _unused = _interpolate_aggregate(trajectories, "best", "mean", 2400)
        cmap = plt.get_cmap("tab10")
        for index in range(k):
            _x, mean = _interpolate_aggregate(trajectories, "p_%d" % index,
                                               "mean", 2400)
            _x, std = _interpolate_aggregate(trajectories, "p_%d" % index,
                                              "std", 2400)
            ax.plot(x, mean, color=cmap(index), label="opérateur %d" % index)
            ax.fill_between(x, np.maximum(0.0, mean - std),
                            np.minimum(1.0, mean + std), color=cmap(index), alpha=0.12)
        ax.set(title="Probabilités Regret Matching — " + instance,
               xlabel="Évaluations", ylabel="Probabilité de sélection")
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(result_dir / ("regret_matching_dynamics_%s.png" % instance),
                    dpi=150)
        plt.close(fig)

    sens_path = result_dir / "sensitivity_runs.csv"
    if sens_path.exists():
        sens_rows = read_rows(sens_path)
        factors = sorted({row.get("sensitivity", "") for row in sens_rows})
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), squeeze=False)
        for ax, factor in zip(axes.flat, factors):
            for instance, color in (("rastrigin10", "#4C78A8"),
                                    ("tsp20", "#F58518")):
                subset = [row for row in sens_rows if row["sensitivity"] == factor
                          and row["instance"] == instance]
                if not subset:
                    continue
                groups = defaultdict(list)
                for row in subset:
                    value = {
                        "eta": float(row["eta"]), "rho": float(row["rho"]),
                        "mu": float(row["mu"]),
                        "update_every": int(row["update_every"]),
                        "population": int(row["population_size"]),
                        "K": int(row["K"]),
                    }[factor]
                    groups[value].append(float(row["best"]))
                points = sorted(groups)
                ax.plot(points, [np.median(groups[p]) for p in points],
                        marker="o", color=color, label=instance)
            ax.set_title(factor)
            ax.set_xlabel(factor)
            ax.set_ylabel("Médiane de la meilleure valeur")
            ax.grid(alpha=0.25)
            ax.legend()
        for ax in axes.flat[len(factors):]:
            ax.set_visible(False)
        fig.tight_layout()
        fig.savefig(result_dir / "sensitivity.png", dpi=150)
        plt.close(fig)


def sensitivity_factor_tests(rows):
    """Friedman tests by seed block, with Holm across tested factors."""
    from scipy.stats import friedmanchisquare
    accessors = {
        "eta": lambda row: float(row["eta"]),
        "rho": lambda row: float(row["rho"]),
        "mu": lambda row: float(row["mu"]),
        "population": lambda row: int(row["population_size"]),
        "update_every": lambda row: int(row["update_every"]),
    }
    results = []
    for instance in sorted({row["instance"] for row in rows}):
        for factor, accessor in accessors.items():
            subset = [row for row in rows if row["instance"] == instance
                      and row.get("sensitivity") == factor]
            by_seed = defaultdict(dict)
            for row in subset:
                by_seed[int(row["seed"])][accessor(row)] = float(row["best"])
            seeds = sorted(seed for seed, values in by_seed.items() if values)
            if len(seeds) < 2:
                continue
            levels = sorted(set.intersection(*[
                set(by_seed[seed]) for seed in seeds]))
            if len(levels) < 3:
                continue
            samples = [[by_seed[seed][level] for seed in seeds]
                       for level in levels]
            statistic, p_value = friedmanchisquare(*samples)
            results.append({
                "instance": instance, "factor": factor,
                "levels": ";".join(str(value) for value in levels),
                "n_levels": len(levels), "n_blocks": len(seeds),
                "test": "Friedman", "statistic": float(statistic),
                "p_raw": float(p_value),
            })
    if results:
        adjusted = holm_adjust([row["p_raw"] for row in results])
        for row, p_value in zip(results, adjusted):
            row["p_holm"] = float(p_value)
            row["significant_holm_0_05"] = int(p_value < 0.05)
    return results


def berlin52_cost_metrics(rows):
    """Explicit optimum gap and runtime summary for Berlin52 test runs."""
    optimum = 7542.0
    selected = [row for row in rows if row["instance"] == "berlin52"
                and row["method"] in ("fixed", "roulette", "game",
                                       "regret_matching")]
    output = []
    fixed_times = {}
    for budget in sorted({row["budget_label"] for row in selected}):
        for method in sorted({row["method"] for row in selected
                              if row["budget_label"] == budget}):
            items = [row for row in selected if row["budget_label"] == budget
                     and row["method"] == method]
            values = np.asarray([float(row["best"]) for row in items])
            seconds = np.asarray([float(row["seconds"]) for row in items])
            mean_seconds = float(np.mean(seconds))
            if method == "fixed":
                fixed_times[budget] = mean_seconds
            output.append({
                "instance": "berlin52", "budget_label": budget,
                "method": method, "n": len(items), "known_optimum": optimum,
                "best_mean": float(np.mean(values)),
                "best_median": float(np.median(values)),
                "gap_mean_percent": float(np.mean((values / optimum - 1.0) * 100.0)),
                "gap_best_percent": float((np.min(values) / optimum - 1.0) * 100.0),
                "seconds_mean": mean_seconds,
            })
    for row in output:
        baseline = fixed_times.get(row["budget_label"])
        row["time_overhead_vs_fixed_percent"] = (
            (row["seconds_mean"] / baseline - 1.0) * 100.0
            if baseline and row["method"] != "fixed" else 0.0)
    return output


def _analysis_history(result_dir: Path):
    """Combine aggregated main traces with a copy of RM traces for plotting."""
    main_path = result_dir / "test_history.csv.gz"
    regret_path = result_dir / "regret_matching_history.csv.gz"
    if not main_path.exists():
        return regret_path if regret_path.exists() else main_path
    if not regret_path.exists():
        return repair_aggregated_history_file(main_path)
    repair_aggregated_history_file(main_path)
    aggregate_history_file(main_path)
    copied = result_dir / ".regret_matching_analysis_history.csv.gz"
    shutil.copyfile(regret_path, copied)
    aggregate_history_file(copied)
    combined = result_dir / "analysis_history.csv.gz"
    seen = set()
    with gzip.open(str(main_path), "rt", encoding="utf-8", newline="") as first:
        reader = csv.DictReader(first)
        fields = reader.fieldnames
        with gzip.open(str(combined), "wt", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for path in (main_path, copied):
                with gzip.open(str(path), "rt", encoding="utf-8", newline="") as source:
                    for row in csv.DictReader(source):
                        key = (row["instance"], row["budget_label"], row["method"],
                               row["evaluations"])
                        if key not in seen:
                            writer.writerow(row)
                            seen.add(key)
    copied.unlink(missing_ok=True)
    return combined


def analyze_campaign(result_dir: Path, rows=None, histories: Optional[Path] = None):
    result_dir = Path(result_dir)
    if rows is None:
        test_file = result_dir / "test_runs.csv"
        runs_file = test_file if test_file.exists() else result_dir / "runs.csv"
        rows = read_rows(runs_file)
        regret_file = result_dir / "regret_matching_runs.csv"
        if regret_file.exists():
            existing = {(row["instance"], row["budget_label"], row["method"],
                         int(row["seed"])) for row in rows}
            rows.extend(row for row in read_rows(regret_file)
                        if (row["instance"], row["budget_label"], row["method"],
                            int(row["seed"])) not in existing)
    if (result_dir / "test_runs.csv").exists():
        write_rows(result_dir / "test_runs_combined.csv", rows)
    summary = summarize(rows)
    write_rows(result_dir / "summary.csv", summary)
    chosen_path = result_dir / "chosen_params.json"
    tests = paired_statistics(rows, chosen_path)
    write_rows(result_dir / "statistical_tests.csv", tests)
    aggregate, pairwise = aggregate_view(summary)
    write_rows(result_dir / "aggregate_summary.csv", aggregate)
    write_rows(result_dir / "aggregate_pairwise.csv", pairwise)
    if (result_dir / "ablation_runs.csv").exists():
        ablation = ablation_statistics(result_dir / "ablation_runs.csv")
        write_rows(result_dir / "ablation_paired.csv", ablation)
    if (result_dir / "credit_ablation_runs.csv").exists():
        credit = ablation_statistics(result_dir / "credit_ablation_runs.csv", credit=True)
        write_rows(result_dir / "credit_ablation_paired.csv", credit)
    sensitivity_path = result_dir / "sensitivity_runs.csv"
    if sensitivity_path.exists():
        factors = sensitivity_factor_tests(read_rows(sensitivity_path))
        write_rows(result_dir / "sensitivity_factor_tests.csv", factors)
    berlin = berlin52_cost_metrics(rows)
    if berlin:
        write_rows(result_dir / "berlin52_cost_metrics.csv", berlin)
    population_path = result_dir / "population10_runs.csv"
    if population_path.exists():
        population_rows = read_rows(population_path)
        write_rows(result_dir / "population10_summary.csv",
                   summarize(population_rows))
        write_rows(result_dir / "population10_statistical_tests.csv",
                   paired_statistics(population_rows, chosen_path))
    history_path = histories or _analysis_history(result_dir)
    if not history_path.exists():
        history_path = result_dir / "history.csv.gz"
    make_figures(result_dir, rows, history_path, chosen_path)
    if result_dir.resolve() == (Path(__file__).resolve().parents[1] / "results").resolve():
        from experiments.report_tables import update_report
        update_report()
    print("Analyses et figures écrites sous %s." % result_dir, flush=True)
    return summary, tests, aggregate
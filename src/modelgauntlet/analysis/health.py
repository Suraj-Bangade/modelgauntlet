"""Statistical health checks for benchmark result sets."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable
from statistics import mean
from typing import Any

from modelgauntlet.normalization import ResultRecord
from modelgauntlet.scoring import latest_results, record_profile


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires values")
    index = probability * (len(ordered) - 1)
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def bootstrap_ci(
    values: list[float], *, seed: int = 42, samples: int = 2000
) -> tuple[float, float] | None:
    """Percentile bootstrap CI over independent benchmark items."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    estimates = [
        mean(rng.choice(values) for _ in range(len(values))) for _ in range(samples)
    ]
    return _percentile(estimates, 0.025), _percentile(estimates, 0.975)


def _item_scores(records: Iterable[ResultRecord]) -> dict[str, dict[str, float]]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for record in latest_results(records):
        if record.grading.earned_points is None or not record.grading.available_points:
            continue
        subject_id = record.identity.subject_id or record.identity.model_id
        grouped[(subject_id, record.identity.test_id)].append(
            record.grading.earned_points / record.grading.available_points
        )
    output: dict[str, dict[str, float]] = defaultdict(dict)
    for (model_id, test_id), values in grouped.items():
        output[model_id][test_id] = mean(values)
    return dict(output)


def _weighted_item_map(
    records: list[ResultRecord], subject_id: str
) -> dict[str, tuple[float, float]]:
    subject_records = [
        record
        for record in records
        if (record.identity.subject_id or record.identity.model_id) == subject_id
        and record.grading.earned_points is not None
        and record.grading.available_points
    ]
    by_item: dict[str, list[ResultRecord]] = defaultdict(list)
    for record in subject_records:
        by_item[record.identity.test_id].append(record)
    representatives = {
        item_id: values[0]
        for item_id, values in by_item.items()
    }
    scores = {
        item_id: mean(
            record.grading.earned_points / record.grading.available_points
            for record in values
        )
        for item_id, values in by_item.items()
    }
    benchmark_items: dict[str, list[str]] = defaultdict(list)
    for item_id, record in representatives.items():
        benchmark_items[record.benchmark.benchmark_id or "__local__"].append(item_id)
    output = {}
    for benchmark_id, item_ids in benchmark_items.items():
        sample = representatives[item_ids[0]]
        if benchmark_id == "__local__":
            for item_id in item_ids:
                output[item_id] = (
                    scores[item_id],
                    representatives[item_id].grading.available_points or 0,
                )
            continue
        if sample.benchmark.aggregation == "category_macro":
            categories: dict[str, list[str]] = defaultdict(list)
            for item_id in item_ids:
                record = representatives[item_id]
                categories[
                    record.benchmark.aggregation_group
                    or record.grading.category
                    or "unknown"
                ].append(item_id)
            category_weight = sample.benchmark.benchmark_weight / len(categories)
            for category_items in categories.values():
                item_weight = category_weight / len(category_items)
                for item_id in category_items:
                    output[item_id] = (scores[item_id], item_weight)
        else:
            item_weight = sample.benchmark.benchmark_weight / len(item_ids)
            for item_id in item_ids:
                output[item_id] = (scores[item_id], item_weight)
    return output


def _weighted_items(
    records: list[ResultRecord], subject_id: str
) -> list[tuple[float, float]]:
    return list(_weighted_item_map(records, subject_id).values())


def _weighted_mean(values: list[tuple[float, float]]) -> float | None:
    total = sum(weight for _, weight in values)
    return sum(value * weight for value, weight in values) / total if total else None


def _weighted_bootstrap_ci(
    values: list[tuple[float, float]], *, seed: int = 42, samples: int = 2000
) -> tuple[float, float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        sampled = [rng.choice(values) for _ in values]
        estimate = _weighted_mean(sampled)
        if estimate is not None:
            estimates.append(estimate)
    return _percentile(estimates, 0.025), _percentile(estimates, 0.975)


def model_item_scores(
    records: Iterable[ResultRecord], model_id: str
) -> dict[str, float]:
    """Return repetition-averaged item scores for one model."""
    return _item_scores(records).get(model_id, {})


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3 or len(left) != len(right):
        return None
    left_mean, right_mean = mean(left), mean(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    denominator = math.sqrt(
        sum((a - left_mean) ** 2 for a in left)
        * sum((b - right_mean) ** 2 for b in right)
    )
    return numerator / denominator if denominator else None


def _item_health(by_model: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    item_ids = sorted({item for scores in by_model.values() for item in scores})
    rows = []
    for item_id in item_ids:
        item_values = []
        rest_values = []
        for scores in by_model.values():
            if item_id not in scores:
                continue
            others = [value for other, value in scores.items() if other != item_id]
            if others:
                item_values.append(scores[item_id])
                rest_values.append(mean(others))
        rows.append(
            {
                "test_id": item_id,
                "empirical_accuracy": mean(item_values) if item_values else None,
                "discrimination": _pearson(item_values, rest_values),
                "model_count": len(item_values),
            }
        )
    return rows


def paired_comparison(
    left: dict[str, float],
    right: dict[str, float],
    *,
    weights: dict[str, float] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    shared = sorted(set(left) & set(right))
    differences = [right[item] - left[item] for item in shared]
    weighted = [
        (difference, (weights or {}).get(item, 1.0))
        for item, difference in zip(shared, differences)
    ]
    ci = _weighted_bootstrap_ci(weighted, seed=seed)
    wins = sum(value > 0 for value in differences)
    losses = sum(value < 0 for value in differences)
    n = wins + losses
    if n:
        tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n)
        p_value = min(1.0, 2 * tail)
    else:
        p_value = None
    return {
        "shared_items": len(shared),
        "mean_delta": _weighted_mean(weighted),
        "bootstrap_ci95": list(ci) if ci else None,
        "sign_test_p_value": p_value,
        "significant": (
            ci is not None and (ci[0] > 0 or ci[1] < 0) and p_value is not None and p_value < 0.05
        ),
    }


def _repeatability(records: list[ResultRecord]) -> dict[str, Any] | None:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for record in records:
        if record.grading.earned_points is None or not record.grading.available_points:
            continue
        grouped[
            (record.identity.subject_id or record.identity.model_id, record.identity.test_id)
        ].append(record.grading.earned_points / record.grading.available_points)
    repeated = [values for values in grouped.values() if len(values) >= 2]
    if len(repeated) < 2:
        return None
    repetitions = min(len(values) for values in repeated)
    matrix = [values[:repetitions] for values in repeated]
    row_means = [mean(values) for values in matrix]
    grand_mean = mean(value for values in matrix for value in values)
    between = repetitions * sum((value - grand_mean) ** 2 for value in row_means)
    between /= len(matrix) - 1
    within = sum(
        sum((value - row_mean) ** 2 for value in values)
        for values, row_mean in zip(matrix, row_means)
    )
    within /= len(matrix) * (repetitions - 1)
    denominator = between + (repetitions - 1) * within
    icc = (between - within) / denominator if denominator else None
    return {
        "repeated_items": len(matrix),
        "repetitions": repetitions,
        "icc_1_1": icc,
    }


def _apply_holm(comparisons: list[dict[str, Any]]) -> None:
    eligible = [
        item for item in comparisons if item.get("sign_test_p_value") is not None
    ]
    ordered = sorted(eligible, key=lambda item: item["sign_test_p_value"])
    running = 0.0
    total = len(ordered)
    for index, item in enumerate(ordered):
        adjusted = min(1.0, (total - index) * item["sign_test_p_value"])
        running = max(running, adjusted)
        item["holm_adjusted_p_value"] = running
        item["significant"] = bool(
            item.get("bootstrap_ci95")
            and (
                item["bootstrap_ci95"][0] > 0
                or item["bootstrap_ci95"][1] < 0
            )
            and running < 0.05
        )


def benchmark_health(
    records: Iterable[ResultRecord],
    *,
    profile: str | None = None,
    benchmark_id: str | None = None,
    expected_records: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    raw = [
        record
        for record in records
        if (profile is None or record_profile(record) == profile)
        and (
            benchmark_id is None
            or record.benchmark.benchmark_id == benchmark_id
        )
    ]
    selected = latest_results(raw)
    by_model = _item_scores(selected)
    model_rows = []
    for model_id, scores in sorted(by_model.items()):
        weighted = _weighted_items(selected, model_id)
        ci = _weighted_bootstrap_ci(weighted, seed=seed)
        model_rows.append(
            {
                "subject_id": model_id,
                "weighted_score": _weighted_mean(weighted),
                "unique_items": len(scores),
                "bootstrap_ci95": list(ci) if ci else None,
            }
        )
    comparisons = []
    model_ids = sorted(by_model)
    item_weights = {
        model_id: _weighted_item_map(selected, model_id) for model_id in model_ids
    }
    for index, left in enumerate(model_ids):
        for right in model_ids[index + 1 :]:
            weights = {
                item_id: mean(
                    [
                        item_weights[left][item_id][1],
                        item_weights[right][item_id][1],
                    ]
                )
                for item_id in set(item_weights[left]) & set(item_weights[right])
            }
            comparisons.append(
                {
                    "left": left,
                    "right": right,
                    **paired_comparison(
                        by_model[left],
                        by_model[right],
                        weights=weights,
                        seed=seed,
                    ),
                }
            )
    _apply_holm(comparisons)
    item_rows = _item_health(by_model)
    ceiling_items = [
        item
        for item in item_rows
        if item["empirical_accuracy"] is not None and item["empirical_accuracy"] >= 0.95
    ]
    public_records = [
        record
        for record in selected
        if record.benchmark.benchmark_id is None
        or record.benchmark.source_url is not None
    ]
    prompt_tests: dict[str, set[str]] = defaultdict(set)
    for record in selected:
        prompt_tests[record.request.prompt_hash].add(record.identity.test_id)
    duplicate_hashes = sum(len(test_ids) > 1 for test_ids in prompt_tests.values())
    warnings = []
    unique_items = len({record.identity.test_id for record in selected})
    if unique_items < 100:
        warnings.append("fewer than 100 unique items; score resolution is limited")
    if item_rows and len(ceiling_items) / len(item_rows) >= 0.25:
        warnings.append("at least 25% of items are saturated at 95% empirical accuracy")
    if public_records:
        warnings.append("public benchmark exposure detected; contamination itself is not measured")
    observed_records = len(selected)
    if expected_records is not None and observed_records != expected_records:
        warnings.append(
            f"planned/observed record mismatch: {expected_records}/{observed_records}"
        )
    return {
        "schema_version": 2,
        "profile": profile,
        "benchmark_id": benchmark_id,
        "independence_unit": "unique benchmark item",
        "unique_items": unique_items,
        "coverage": {
            "expected_records": expected_records,
            "observed_records": observed_records,
            "fraction": (
                observed_records / expected_records
                if expected_records
                else None
            ),
        },
        "models": model_rows,
        "items": item_rows,
        "pairwise_comparisons": comparisons,
        "saturation": {
            "ceiling_items": len(ceiling_items),
            "ceiling_fraction": len(ceiling_items) / len(item_rows) if item_rows else None,
        },
        "exposure": {
            "public_or_static_records": len(public_records),
            "duplicate_prompt_hashes": duplicate_hashes,
            "public_content_exposure": bool(public_records),
            "contamination_status": "not_measured",
        },
        "repeatability": _repeatability(selected),
        "warnings": warnings,
    }

"""Transparent point allocation for apples-to-apples comparisons."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable
from statistics import mean, median
from typing import Any

from modelgauntlet.config.suites import ScoreWeights
from modelgauntlet.normalization import ResultRecord

_AGENT_CATEGORIES = {"agentic"}


def record_profile(result: ResultRecord) -> str:
    if result.benchmark.profile is not None:
        return result.benchmark.profile
    if result.grading.category in _AGENT_CATEGORIES:
        return "agent_system"
    if result.grading.category == "deployment" or result.request.protocol == "guidellm":
        return "deployment"
    return "capability"


def _subject(result: ResultRecord) -> str:
    return result.identity.subject_id or result.identity.model_id


def latest_results(results: Iterable[ResultRecord]) -> list[ResultRecord]:
    """Return only the latest attempt for each matrix cell."""
    latest: dict[tuple[str, str, int], ResultRecord] = {}
    for result in results:
        key = (_subject(result), result.identity.test_id, result.identity.repetition)
        if key not in latest or result.identity.attempt >= latest[key].identity.attempt:
            latest[key] = result
    return list(latest.values())


def comparability_key(results: Iterable[ResultRecord]) -> str:
    """Fingerprint test inputs and modes, excluding candidate model identity."""
    cells = sorted(
        {
            (
                result.identity.test_id,
                result.identity.repetition,
                result.request.prompt_hash,
                result.request.comparison_mode,
                json.dumps(result.request.parameters, sort_keys=True),
                result.benchmark.benchmark_id,
                result.benchmark.benchmark_release,
                result.benchmark.harness,
                result.benchmark.harness_version,
                result.benchmark.official_settings,
                result.benchmark.aggregation,
                result.benchmark.aggregation_group,
                result.benchmark.benchmark_weight,
            )
            for result in results
        }
    )
    return hashlib.sha256(json.dumps(cells).encode()).hexdigest()[:16]


def _ratio_score(best: float | None, value: float | None) -> float | None:
    if best is None or value is None:
        return None
    if value == 0:
        return 100.0 if best == 0 else 0.0
    return min(100.0, 100.0 * best / value)


def _higher_score(best: float | None, value: float | None) -> float | None:
    if best is None or value is None or best == 0:
        return None
    return min(100.0, 100.0 * value / best)


def _point_ratio(records: list[ResultRecord]) -> float | None:
    graded = [
        record
        for record in records
        if record.grading.available_points is not None
        and record.grading.earned_points is not None
    ]
    available = sum(record.grading.available_points or 0 for record in graded)
    if available == 0:
        return None
    return sum(record.grading.earned_points or 0 for record in graded) / available


def _benchmark_groups(records: list[ResultRecord]) -> dict[str, list[ResultRecord]]:
    grouped: dict[str, list[ResultRecord]] = defaultdict(list)
    for record in records:
        grouped[record.benchmark.benchmark_id or "__local__"].append(record)
    return grouped


def _benchmark_score(records: list[ResultRecord]) -> float | None:
    if records[0].benchmark.aggregation != "category_macro":
        return _point_ratio(records)
    categories: dict[str, list[ResultRecord]] = defaultdict(list)
    for record in records:
        categories[
            record.benchmark.aggregation_group or record.grading.category or "unknown"
        ].append(record)
    scores = [_point_ratio(group) for group in categories.values()]
    available = [score for score in scores if score is not None]
    return mean(available) if available else None


def _quality(records: list[ResultRecord], categories: set[str] | None = None) -> float | None:
    selected = [
        record
        for record in records
        if categories is None or record.grading.category in categories
    ]
    weighted = []
    for group in _benchmark_groups(selected).values():
        score = _benchmark_score(group)
        if score is not None:
            weighted.append((score, group[0].benchmark.benchmark_weight))
    weight = sum(item[1] for item in weighted)
    return 100 * sum(score * item_weight for score, item_weight in weighted) / weight if weight else None


def _quality_coverage(
    records: list[ResultRecord], categories: set[str] | None = None
) -> float | None:
    selected = [
        record
        for record in records
        if record.grading.available_points is not None
        and (categories is None or record.grading.category in categories)
    ]
    weighted = []
    for group in _benchmark_groups(selected).values():
        if group[0].benchmark.aggregation == "category_macro":
            category_groups: dict[str, list[ResultRecord]] = defaultdict(list)
            for record in group:
                category_groups[
                    record.benchmark.aggregation_group
                    or record.grading.category
                    or "unknown"
                ].append(record)
            category_coverages = []
            for category_group in category_groups.values():
                total = sum(record.grading.available_points or 0 for record in category_group)
                graded = sum(
                    record.grading.available_points or 0
                    for record in category_group
                    if record.grading.earned_points is not None
                )
                category_coverages.append(graded / total if total else 0)
            coverage = mean(category_coverages)
        else:
            total = sum(record.grading.available_points or 0 for record in group)
            graded = sum(
                record.grading.available_points or 0
                for record in group
                if record.grading.earned_points is not None
            )
            coverage = graded / total if total else 0
        weighted.append((coverage, group[0].benchmark.benchmark_weight))
    weight = sum(item[1] for item in weighted)
    return sum(value * item_weight for value, item_weight in weighted) / weight if weight else None


def _bootstrap_item_ci(values: list[float], seed: int = 42) -> tuple[float, float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    estimates = sorted(
        mean(rng.choice(values) for _ in values) for _ in range(2000)
    )
    return estimates[49], estimates[1949]


def _raw_metrics(records: list[ResultRecord]) -> dict[str, Any]:
    successful = [record for record in records if record.outcome.status == "success"]
    capability_records = [
        record for record in records if record_profile(record) == "capability"
    ]
    agent_records = [
        record for record in records if record_profile(record) == "agent_system"
    ]
    deployment_records = [
        record for record in records if record_profile(record) == "deployment"
    ]
    deployment_successful = [
        record for record in deployment_records if record.outcome.status == "success"
    ]
    token_records = [
        record
        for record in capability_records
        if record.outcome.status == "success"
        if (record.usage.input_tokens is not None or record.usage.output_tokens is not None)
        and (record.grading.earned_points or 0) > 0
    ]
    earned_for_tokens = sum(record.grading.earned_points or 0 for record in token_records)
    tokens_per_point = (
        sum(
            (record.usage.input_tokens or 0) + (record.usage.output_tokens or 0)
            for record in token_records
        )
        / earned_for_tokens
        if earned_for_tokens
        else None
    )
    latencies = [
        record.timing.total_ms
        for record in successful
        if record.timing.total_ms is not None
    ]
    deployment_latencies = [
        record.timing.total_ms
        for record in deployment_successful
        if record.timing.total_ms is not None
    ]
    throughputs = [
        record.serving.output_tokens_per_second
        for record in deployment_successful
        if record.serving.output_tokens_per_second is not None
    ]
    item_samples: dict[str, list[float]] = defaultdict(list)
    for record in capability_records:
        if record.grading.available_points and record.grading.earned_points is not None:
            item_samples[record.identity.test_id].append(
                100 * record.grading.earned_points / record.grading.available_points
            )
    quality_samples = [
        mean(values)
        for values in item_samples.values()
    ]
    quality_ci95 = _bootstrap_item_ci(quality_samples)
    sorted_latencies = sorted(latencies)
    p95_index = round(0.95 * (len(sorted_latencies) - 1)) if sorted_latencies else None
    return {
        "quality": _quality(capability_records),
        "quality_coverage": _quality_coverage(capability_records),
        "reliability": 100 * len(successful) / len(records) if records else None,
        "deployment_reliability": (
            100 * len(deployment_successful) / len(deployment_records)
            if deployment_records
            else None
        ),
        "agent_effectiveness": _quality(agent_records),
        "agent_coverage": _quality_coverage(agent_records),
        "tokens_per_earned_point": tokens_per_point,
        "latency_p50_ms": median(latencies) if latencies else None,
        "latency_p95_ms": sorted_latencies[p95_index] if p95_index is not None else None,
        "deployment_latency_p50_ms": (
            median(deployment_latencies) if deployment_latencies else None
        ),
        "output_tokens_per_second": mean(throughputs) if throughputs else None,
        "quality_mean": mean(quality_samples) if quality_samples else None,
        "quality_ci95": list(quality_ci95) if quality_ci95 else None,
        "cost_usd": sum(
            record.usage.estimated_cost_usd or 0
            for record in successful
            if record.usage.estimated_cost_usd is not None
        )
        or None,
        "graded_coverage": _quality_coverage(records) or 0,
    }


def build_scorecards(
    results: Iterable[ResultRecord],
    weights: ScoreWeights | None = None,
) -> list[dict[str, Any]]:
    """Build peer-relative scorecards; dimensions remain independently visible."""
    weights = weights or ScoreWeights()
    current = latest_results(results)
    grouped: dict[str, list[ResultRecord]] = defaultdict(list)
    for result in current:
        grouped[_subject(result)].append(result)
    raw = {subject_id: _raw_metrics(records) for subject_id, records in grouped.items()}
    token_values = [
        metrics["tokens_per_earned_point"]
        for metrics in raw.values()
        if metrics["tokens_per_earned_point"] is not None
    ]
    latency_values = [
        metrics["latency_p50_ms"]
        for metrics in raw.values()
        if metrics["latency_p50_ms"] is not None
    ]
    deployment_latency_values = [
        metrics["deployment_latency_p50_ms"]
        for metrics in raw.values()
        if metrics["deployment_latency_p50_ms"] is not None
    ]
    throughput_values = [
        metrics["output_tokens_per_second"]
        for metrics in raw.values()
        if metrics["output_tokens_per_second"] is not None
    ]
    has_peers = len(raw) > 1
    best_tokens = min(token_values) if token_values and has_peers else None
    best_latency = min(latency_values) if latency_values and has_peers else None
    best_deployment_latency = (
        min(deployment_latency_values)
        if deployment_latency_values and has_peers
        else None
    )
    best_throughput = max(throughput_values) if throughput_values and has_peers else None
    key = comparability_key(current)
    cards = []
    weight_map = weights.model_dump()
    for subject_id, metrics in sorted(raw.items()):
        records = grouped[subject_id]
        model_ids = sorted({record.identity.model_id for record in records})
        model_id = model_ids[0] if len(model_ids) == 1 else ",".join(model_ids)
        dimensions = {
            "quality": metrics["quality"],
            "reliability": metrics["reliability"],
            "efficiency": _ratio_score(best_tokens, metrics["tokens_per_earned_point"]),
            "serving_performance": _ratio_score(best_latency, metrics["latency_p50_ms"]),
            "agent_effectiveness": metrics["agent_effectiveness"],
        }
        points = {
            name: (score * weight_map[name] / 100 if score is not None else None)
            for name, score in dimensions.items()
        }
        available = sum(weight_map[name] for name, score in dimensions.items() if score is not None)
        earned = sum(value for value in points.values() if value is not None)
        capability_complete = metrics["quality_coverage"] == 1
        agent_complete = (
            metrics["agent_coverage"] == 1 and metrics["agent_effectiveness"] is not None
        )
        deployment_values = {
            "reliability": metrics["deployment_reliability"],
            "latency": _ratio_score(
                best_deployment_latency, metrics["deployment_latency_p50_ms"]
            ),
            "throughput": _higher_score(
                best_throughput, metrics["output_tokens_per_second"]
            ),
        }
        deployment_complete = all(value is not None for value in deployment_values.values())
        deployment_score = (
            mean(value for value in deployment_values.values() if value is not None)
            if deployment_complete
            else None
        )
        cards.append(
            {
                "model_id": model_id,
                "subject_id": subject_id,
                "comparability_key": key,
                "dimensions": dimensions,
                "points": points,
                "points_earned": round(earned, 4),
                "points_available": available,
                "normalized_score": (
                    round(earned, 4)
                    if available == 100 and metrics["graded_coverage"] == 1
                    else None
                ),
                "coverage": metrics["graded_coverage"],
                "scorecards": {
                    "capability": {
                        "score": metrics["quality"],
                        "coverage": metrics["quality_coverage"],
                        "publishable": capability_complete,
                    },
                    "agent_system": {
                        "score": metrics["agent_effectiveness"],
                        "coverage": metrics["agent_coverage"],
                        "publishable": agent_complete,
                    },
                    "deployment": {
                        "score": deployment_score,
                        "dimensions": deployment_values,
                        "publishable": deployment_complete,
                    },
                },
                "raw_metrics": {
                    key: value
                    for key, value in metrics.items()
                    if key
                    not in {
                        "quality",
                        "quality_coverage",
                        "reliability",
                        "agent_effectiveness",
                        "agent_coverage",
                    }
                },
            }
        )
    return cards


def build_cross_run_scorecards(
    runs: dict[str, Iterable[ResultRecord]],
    weights: ScoreWeights | None = None,
    *,
    include_serving: bool = True,
) -> list[dict[str, Any]]:
    """Re-normalize peer-relative dimensions across independently stored runs."""
    combined = []
    for run_id, results in runs.items():
        for result in latest_results(results):
            copy = result.model_copy(deep=True)
            copy.identity.model_id = f"{run_id}/{result.identity.model_id}"
            if result.identity.subject_id is not None:
                copy.identity.subject_id = f"{run_id}/{result.identity.subject_id}"
            if not include_serving:
                copy.timing.total_ms = None
                copy.timing.ttft_ms = None
                copy.timing.tpot_ms = None
            combined.append(copy)
    return build_scorecards(combined, weights)

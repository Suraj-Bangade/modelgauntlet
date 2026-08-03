import pytest

from modelgauntlet.normalization import ResultRecord
from modelgauntlet.scoring import (
    build_cross_run_scorecards,
    build_scorecards,
    latest_results,
)


def result(
    model: str,
    test: str,
    *,
    score: float,
    latency: float,
    tokens: int,
    status: str = "success",
    attempt: int = 1,
    category: str = "reasoning",
) -> ResultRecord:
    record = ResultRecord.new_request(
        run_id="run",
        test_id=test,
        model_id=model,
        repetition=1,
        protocol="openai_compatible",
        prompt_hash=f"hash-{test}",
    )
    record.identity.attempt = attempt
    record.outcome.status = status
    record.grading.category = category
    record.grading.available_points = 10
    record.grading.earned_points = score * 10
    record.grading.grading_method = "objective"
    record.timing.total_ms = latency
    record.usage.input_tokens = tokens // 2
    record.usage.output_tokens = tokens - tokens // 2
    return record


def test_scorecards_keep_dimensions_and_allocate_points():
    results = [
        result("accurate", "a", score=1, latency=200, tokens=100),
        result("accurate", "b", score=0.8, latency=200, tokens=100, category="coding"),
        result("fast", "a", score=0.5, latency=100, tokens=50),
        result("fast", "b", score=0.5, latency=100, tokens=50, category="coding"),
    ]
    cards = {card["model_id"]: card for card in build_scorecards(results)}
    assert cards["accurate"]["dimensions"]["quality"] == pytest.approx(90)
    assert cards["fast"]["dimensions"]["quality"] == pytest.approx(50)
    assert cards["fast"]["dimensions"]["efficiency"] == 100
    assert cards["fast"]["dimensions"]["serving_performance"] == 100
    assert cards["accurate"]["dimensions"]["efficiency"] == pytest.approx(90)
    assert cards["accurate"]["comparability_key"] == cards["fast"]["comparability_key"]
    assert cards["accurate"]["points_available"] == 100


def test_latest_attempt_prevents_rerun_double_counting():
    first = result("model", "a", score=0, latency=100, tokens=10, attempt=1)
    second = result("model", "a", score=1, latency=100, tokens=10, attempt=2)
    latest = latest_results([first, second])
    assert latest == [second]
    assert build_scorecards([first, second])[0]["dimensions"]["quality"] == 100


def test_missing_usage_reduces_point_coverage_instead_of_guessing_zero():
    record = result("model", "a", score=1, latency=100, tokens=10)
    record.usage.input_tokens = None
    record.usage.output_tokens = None
    card = build_scorecards([record])[0]
    assert card["dimensions"]["efficiency"] is None
    assert card["points"]["efficiency"] is None
    assert card["dimensions"]["serving_performance"] is None
    assert card["points_available"] == 70


def test_incorrect_empty_answers_do_not_win_efficiency_points():
    record = result("wrong", "a", score=0, latency=1, tokens=1)
    card = build_scorecards([record])[0]
    assert card["dimensions"]["efficiency"] is None


def test_cross_run_comparison_renormalizes_isolated_models_together():
    old = result("model", "a", score=0.8, latency=200, tokens=100)
    old.identity.run_id = "old"
    new = result("model", "a", score=0.9, latency=100, tokens=50)
    new.identity.run_id = "new"
    cards = {
        card["model_id"]: card
        for card in build_cross_run_scorecards({"old": [old], "new": [new]})
    }
    assert cards["new/model"]["dimensions"]["efficiency"] == 100
    assert cards["new/model"]["dimensions"]["serving_performance"] == 100
    assert cards["old/model"]["dimensions"]["serving_performance"] == 50


def test_cross_run_environment_drift_can_suppress_serving_scores():
    cards = build_cross_run_scorecards(
        {
            "old": [result("model", "a", score=1, latency=200, tokens=100)],
            "new": [result("model", "a", score=1, latency=100, tokens=100)],
        },
        include_serving=False,
    )
    assert all(card["dimensions"]["serving_performance"] is None for card in cards)

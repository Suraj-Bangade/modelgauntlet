import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from modelgauntlet.benchmarks.packs import load_pack
from modelgauntlet.config.models import ModelsFile, resolve_env_reference
from modelgauntlet.config.suites import ScoreWeights, SuiteConfig


def test_all_shipped_suites_and_packs_validate():
    for suite_path in Path("suites").glob("*.yaml"):
        suite = SuiteConfig.model_validate_json(
            json.dumps(yaml.safe_load(suite_path.read_text()))
        )
        for selection in suite.tests:
            tests = load_pack(selection.pack)
            assert tests
            assert len({test.id for test in tests}) == len(tests)


def test_comprehensive_suite_has_challenging_breadth():
    payload = yaml.safe_load(Path("suites/comprehensive.yaml").read_text())
    suite = SuiteConfig.model_validate(payload)
    tests = [test for selection in suite.tests for test in load_pack(selection.pack)]
    categories = {test.category for test in tests}
    assert len(tests) >= 20
    assert {"reasoning", "coding", "writing", "structured_output"} <= categories
    assert sum(test.difficulty for test in tests) / len(tests) >= 4
    assert sum(test.points for test in tests) >= 250


def test_long_context_pack_generates_deterministic_needles():
    first = load_pack("long-context")
    second = load_pack("long-context")
    assert [test.prompt for test in first] == [test.prompt for test in second]
    assert len(first[1].prompt.splitlines()) > 1_000
    lines = first[1].prompt.splitlines()
    needle_index = next(
        index for index, line in enumerate(lines) if line.startswith("deployment-token=")
    )
    assert 500 < needle_index < 700


def test_score_weight_budget_must_equal_100():
    with pytest.raises(ValidationError, match="total 100"):
        ScoreWeights(quality=10, reliability=10, efficiency=10, serving_performance=10)


def test_duplicate_model_ids_are_rejected():
    payload = {
        "models": [
            {"id": "same", "protocol": "openai", "model": "one"},
            {"id": "same", "protocol": "anthropic", "model": "two"},
        ]
    }
    with pytest.raises(ValidationError, match="unique"):
        ModelsFile.model_validate(payload)


def test_missing_environment_reference_fails(monkeypatch):
    monkeypatch.delenv("MODELGAUNTLET_MISSING", raising=False)
    with pytest.raises(ValueError, match="not set"):
        resolve_env_reference("${MODELGAUNTLET_MISSING}")


def test_plain_configuration_value_is_not_treated_as_environment_reference():
    assert resolve_env_reference("gpt-test") == "gpt-test"


def test_raw_api_key_cannot_be_placed_in_api_key_env():
    with pytest.raises(ValidationError, match="environment variable name"):
        ModelsFile.model_validate(
            {
                "models": [
                    {
                        "id": "unsafe",
                        "protocol": "openai",
                        "model": "model",
                        "api_key_env": "sk-live-secret",
                    }
                ]
            }
        )


def test_published_result_schema_tracks_comparability_and_scoring_fields():
    schema = json.loads(Path("schemas/result.schema.json").read_text())
    identity = schema["properties"]["identity"]["properties"]
    request = schema["properties"]["request"]["properties"]
    usage = schema["properties"]["usage"]["properties"]
    grading = schema["properties"]["grading"]["properties"]
    assert "benchmark" not in schema["required"]
    assert "serving" not in schema["required"]
    assert "comparison_mode" not in schema["properties"]["request"]["required"]
    assert "attempt" in identity
    assert {"comparison_mode", "finished_at"} <= request.keys()
    assert "estimated_cost_usd" in usage
    assert {"earned_points", "grading_method", "assertion_results"} <= grading.keys()

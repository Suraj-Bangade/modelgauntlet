import csv
import json

from modelgauntlet.normalization import ResultRecord
from modelgauntlet.reporting.reports import write_report
from modelgauntlet.storage import append_result, create_run_directory


def test_report_writes_scorecards_metrics_and_failures(tmp_path):
    run_path = create_run_directory(tmp_path, "report-run")
    record = ResultRecord.new_request(
        run_id="report-run",
        test_id="hard-test",
        model_id="candidate",
        repetition=1,
        protocol="openai_compatible",
        prompt_hash="hash",
    )
    record.outcome.status = "failure"
    record.outcome.error_type = "<connection refused>"
    record.grading.category = "reasoning"
    record.grading.available_points = 20
    record.grading.earned_points = 0
    record.grading.grading_method = "objective"
    append_result(run_path / "results.jsonl", record)
    output = write_report(run_path)
    expected = {
        "comparison.json",
        "metrics.csv",
        "executive-summary.md",
        "technical-report.html",
        "failures.html",
    }
    assert expected <= {path.name for path in output.iterdir()}
    card = json.loads((output / "comparison.json").read_text())[0]
    assert card["dimensions"]["quality"] == 0
    assert card["dimensions"]["reliability"] == 0
    with (output / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["test_id"] == "hard-test"
    failures = (output / "failures.html").read_text()
    assert "&lt;connection refused&gt;" in failures
    assert "<connection refused>" not in failures


def test_legacy_manifest_without_purpose_retains_publishable_score(tmp_path):
    run_path = create_run_directory(tmp_path, "legacy-run")
    (run_path / "run.json").write_text(
        json.dumps(
            {
                "suite": {
                    "score_weights": {
                        "quality": 100,
                        "reliability": 0,
                        "efficiency": 0,
                        "serving_performance": 0,
                        "agent_effectiveness": 0,
                    }
                }
            }
        )
    )
    record = ResultRecord.new_request(
        run_id="legacy-run",
        test_id="legacy-test",
        model_id="legacy-model",
        repetition=1,
        protocol="fixture",
        prompt_hash="legacy",
    )
    record.outcome.status = "success"
    record.grading.available_points = 1
    record.grading.earned_points = 1
    record.grading.grading_method = "objective"
    append_result(run_path / "results.jsonl", record)
    output = write_report(run_path)
    card = json.loads((output / "comparison.json").read_text())[0]
    assert card["purpose"] is None
    assert card["normalized_score"] == 100
    assert card["scorecards"]["capability"]["publishable"] is True

import json

import pytest
import yaml

from modelgauntlet.judging.agent_harness import export_agent_tasks, import_agent_judgments
from modelgauntlet.normalization import ResultRecord
from modelgauntlet.storage import append_result, create_run_directory, read_results


def create_subjective_run(tmp_path):
    prompts = tmp_path / "benchmarks" / "prompts"
    prompts.mkdir(parents=True)
    (prompts / "writing.yaml").write_text(
        yaml.safe_dump(
            {
                "tests": [
                    {
                        "id": "writing",
                        "prompt": "Write a precise incident summary.",
                        "category": "writing",
                        "difficulty": 5,
                        "points": 20,
                        "rubric": "Factual accuracy and clarity.",
                    }
                ]
            }
        )
    )
    run_path = create_run_directory(tmp_path / "results", "agent-run")
    (run_path / "run.json").write_text(
        json.dumps(
            {
                "run_id": "agent-run",
                "suite": {"tests": [{"pack": "writing"}]},
                "model_ids": ["secret-candidate"],
                "model_snapshots": [
                    {"id": "secret-candidate", "model": "candidate-model"}
                ],
                "test_ids": ["writing"],
            }
        )
    )
    artifact = run_path / "raw-artifacts" / "answer.json"
    artifact.write_text(json.dumps({"text": "A precise summary.", "response": {}}))
    record = ResultRecord.new_request(
        run_id="agent-run",
        test_id="writing",
        model_id="secret-candidate",
        repetition=1,
        protocol="openai_compatible",
        prompt_hash="hash",
    )
    record.outcome.status = "success"
    record.outcome.output_path = str(artifact)
    append_result(run_path / "results.jsonl", record)
    return run_path, tmp_path / "benchmarks"


def test_agent_self_export_is_blind_and_import_is_audited(tmp_path):
    run_path, benchmark_dir = create_subjective_run(tmp_path)
    tasks_path = export_agent_tasks(run_path, benchmark_dir=benchmark_dir)
    task = json.loads(tasks_path.read_text().strip())
    assert "secret-candidate" not in tasks_path.read_text()
    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        json.dumps({"task_id": task["task_id"], "score": 85, "reason": "clear"}) + "\n"
    )
    audit = import_agent_judgments(
        run_path,
        responses,
        harness="cursor",
        harness_model="judge-model",
        harness_version="1.0",
    )
    record = read_results(run_path / "results.jsonl")[0]
    assert record.grading.judge_score == 0.85
    assert record.grading.earned_points == 17
    assert record.grading.judge_model == "agent:self:cursor"
    audit_entry = json.loads(audit.read_text().strip())
    assert audit_entry["judge"]["identity_verification"] == "self-reported"


def test_agent_self_import_requires_complete_tasks_and_blocks_same_model(tmp_path):
    run_path, benchmark_dir = create_subjective_run(tmp_path)
    export_agent_tasks(run_path, benchmark_dir=benchmark_dir)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError, match="judgment set mismatch"):
        import_agent_judgments(run_path, empty, harness="cursor")
    task = json.loads((run_path / "agent-judge-tasks.jsonl").read_text().strip())
    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        json.dumps({"task_id": task["task_id"], "score": 50, "reason": "ok"}) + "\n"
    )
    with pytest.raises(ValueError, match="matches candidate"):
        import_agent_judgments(
            run_path,
            responses,
            harness="cursor",
            harness_model="candidate-model",
        )

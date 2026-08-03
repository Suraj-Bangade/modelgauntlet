import json

import pytest
import yaml

from modelgauntlet.config.models import ModelConfig
from modelgauntlet.judging.model_judge import judge_run
from modelgauntlet.normalization import ResultRecord
from modelgauntlet.storage import append_result, create_run_directory, read_results


@pytest.mark.anyio
async def test_subjective_judging_is_blind_repeated_and_audited(tmp_path, monkeypatch):
    prompts = tmp_path / "benchmarks" / "prompts"
    prompts.mkdir(parents=True)
    (prompts / "writing.yaml").write_text(
        yaml.safe_dump(
            {
                "tests": [
                    {
                        "id": "writing",
                        "prompt": "Write clearly.",
                        "category": "writing",
                        "difficulty": 5,
                        "points": 20,
                        "rubric": "Clarity and correctness.",
                    }
                ]
            }
        )
    )
    run_path = create_run_directory(tmp_path / "results", "judge-run")
    (run_path / "run.json").write_text(
        json.dumps(
            {
                "run_id": "judge-run",
                "suite": {"tests": [{"pack": "writing"}]},
                "model_ids": ["secret-model"],
                "test_ids": ["writing"],
            }
        )
    )
    artifact = run_path / "raw-artifacts" / "answer.json"
    artifact.write_text(json.dumps({"text": "A clear answer.", "response": {}}))
    record = ResultRecord.new_request(
        run_id="judge-run",
        test_id="writing",
        model_id="secret-model",
        repetition=1,
        protocol="openai_compatible",
        prompt_hash="hash",
    )
    record.outcome.status = "success"
    record.outcome.output_path = str(artifact)
    append_result(run_path / "results.jsonl", record)
    prompts_seen = []

    async def fake_complete(model, prompt, **kwargs):
        prompts_seen.append(prompt)
        return {
            "choices": [
                {"message": {"content": '{"score": 80, "reason": "clear and correct"}'}}
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }

    monkeypatch.setattr("modelgauntlet.judging.model_judge.complete", fake_complete)
    audit = await judge_run(
        run_path,
        judge=ModelConfig(
            id="judge",
            protocol="openai_compatible",
            model="judge-model",
            base_url="http://judge/v1",
        ),
        repetitions=3,
        benchmark_dir=tmp_path / "benchmarks",
    )
    graded = read_results(run_path / "results.jsonl")[0]
    assert graded.grading.judge_score == 0.8
    assert graded.grading.earned_points == 16
    assert graded.grading.judge_tokens == 75
    assert len(audit.read_text().splitlines()) == 3
    assert all("secret-model" not in prompt for prompt in prompts_seen)


@pytest.mark.anyio
async def test_pairwise_judging_randomizes_labels_and_records_scores(tmp_path, monkeypatch):
    prompts = tmp_path / "benchmarks" / "prompts"
    prompts.mkdir(parents=True)
    (prompts / "writing.yaml").write_text(
        yaml.safe_dump(
            {
                "tests": [
                    {
                        "id": "writing",
                        "prompt": "Write clearly.",
                        "category": "writing",
                        "difficulty": 5,
                        "points": 20,
                        "rubric": "Clarity.",
                    }
                ]
            }
        )
    )
    run_path = create_run_directory(tmp_path / "results", "pairwise-run")
    (run_path / "run.json").write_text(
        json.dumps(
            {
                "run_id": "pairwise-run",
                "suite": {"tests": [{"pack": "writing"}]},
                "model_ids": ["one", "two"],
                "test_ids": ["writing"],
            }
        )
    )
    for model_id, text in (("one", "first"), ("two", "second")):
        artifact = run_path / "raw-artifacts" / f"{model_id}.json"
        artifact.write_text(json.dumps({"text": text, "response": {}}))
        record = ResultRecord.new_request(
            run_id="pairwise-run",
            test_id="writing",
            model_id=model_id,
            repetition=1,
            protocol="openai_compatible",
            prompt_hash="hash",
        )
        record.outcome.status = "success"
        record.outcome.output_path = str(artifact)
        append_result(run_path / "results.jsonl", record)

    async def fake_complete(model, prompt, **kwargs):
        content = (
            '{"winner":"A","reason":"better"}'
            if prompt.startswith("Compare two")
            else '{"score": 60, "reason": "adequate"}'
        )
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }

    monkeypatch.setattr("modelgauntlet.judging.model_judge.complete", fake_complete)
    await judge_run(
        run_path,
        judge=ModelConfig(
            id="judge",
            protocol="openai_compatible",
            model="judge",
            base_url="http://judge/v1",
        ),
        repetitions=2,
        benchmark_dir=tmp_path / "benchmarks",
        pairwise=True,
    )
    records = read_results(run_path / "results.jsonl")
    assert all(record.grading.judge_score is not None for record in records)
    audit = [json.loads(line) for line in (run_path / "judge-audit.jsonl").read_text().splitlines()]
    assert sum(entry.get("type") == "pairwise" for entry in audit) == 2

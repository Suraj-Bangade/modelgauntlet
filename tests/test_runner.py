import asyncio
import json

import pytest
import yaml

from modelgauntlet.config.models import ModelConfig, Pricing
from modelgauntlet.config.suites import ExecutionConfig, PackSelection, SuiteConfig
from modelgauntlet.engines.runner import execute
from modelgauntlet.storage import read_results


def write_pack(tmp_path, tests):
    prompts = tmp_path / "benchmarks" / "prompts"
    prompts.mkdir(parents=True)
    (prompts / "pack.yaml").write_text(yaml.safe_dump({"tests": tests}))
    return tmp_path / "benchmarks"


def objective_test(test_id: str):
    return {
        "id": test_id,
        "prompt": test_id,
        "category": "reasoning",
        "difficulty": 4,
        "points": 10,
        "assertions": [{"type": "exact", "value": "OK"}],
    }


def suite(**execution):
    return SuiteConfig(
        name="test",
        tests=[PackSelection(pack="pack")],
        execution=ExecutionConfig(**execution),
    )


def model(**updates):
    payload = {
        "id": "candidate",
        "protocol": "openai_compatible",
        "model": "mock",
        "base_url": "http://mock/v1",
    }
    payload.update(updates)
    return ModelConfig(**payload)


@pytest.mark.anyio
async def test_runner_honors_concurrency_timeout_and_cost(tmp_path, monkeypatch):
    benchmark_dir = write_pack(tmp_path, [objective_test(str(index)) for index in range(4)])
    active = 0
    maximum_active = 0

    async def fake_complete(*args, **kwargs):
        nonlocal active, maximum_active
        active += 1
        maximum_active = max(maximum_active, active)
        await asyncio.sleep(0.01)
        active -= 1
        return {
            "choices": [{"message": {"content": "OK"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    monkeypatch.setattr("modelgauntlet.engines.runner.complete", fake_complete)
    _, run_path = await execute(
        models=[
            model(
                pricing=Pricing(input_per_million=1, output_per_million=2),
            )
        ],
        suite=suite(concurrency=2, retries=0, timeout_seconds=2),
        results_dir=tmp_path / "results",
        benchmark_dir=benchmark_dir,
    )
    records = read_results(run_path / "results.jsonl")
    manifest = json.loads((run_path / "run.json").read_text())
    assert maximum_active == 2
    assert all(record.grading.earned_points == 10 for record in records)
    assert all(record.usage.estimated_cost_usd == pytest.approx(0.00014) for record in records)
    assert manifest["runtime_fingerprint"]
    assert manifest["deployment_fingerprints"]["candidate"]
    assert manifest["model_snapshots"][0]["pricing"]["input_per_million"] == 1
    assert "api_key" not in json.dumps(manifest).lower()


@pytest.mark.anyio
async def test_runner_retries_and_reruns_only_failures(tmp_path, monkeypatch):
    benchmark_dir = write_pack(tmp_path, [objective_test("retry")])
    calls = 0

    async def flaky(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise RuntimeError("temporary")
        return {"choices": [{"message": {"content": "OK"}}], "usage": {}}

    monkeypatch.setattr("modelgauntlet.engines.runner.complete", flaky)
    config = suite(concurrency=1, retries=1, timeout_seconds=2)
    run_id, run_path = await execute(
        models=[model()],
        suite=config,
        results_dir=tmp_path / "results",
        benchmark_dir=benchmark_dir,
    )
    first = read_results(run_path / "results.jsonl")
    assert first[-1].outcome.status == "failure"
    assert first[-1].identity.attempt == 1
    await execute(
        models=[model()],
        suite=config,
        results_dir=tmp_path / "results",
        benchmark_dir=benchmark_dir,
        run_id=run_id,
    )
    records = read_results(run_path / "results.jsonl")
    assert records[-1].outcome.status == "success"
    assert records[-1].identity.attempt == 2
    assert records[-1].usage.retries == 0


@pytest.mark.anyio
async def test_strict_mode_ignores_model_native_defaults(tmp_path, monkeypatch):
    benchmark_dir = write_pack(tmp_path, [objective_test("params")])
    observed = []

    async def capture(*args, **kwargs):
        observed.append(kwargs["parameters"])
        return {"choices": [{"message": {"content": "OK"}}], "usage": {}}

    monkeypatch.setattr("modelgauntlet.engines.runner.complete", capture)
    candidate = model(default_parameters={"temperature": 0.9, "reasoning_effort": "high"})
    strict = suite(concurrency=1, retries=0, common_parameters={"temperature": 0})
    await execute(
        models=[candidate],
        suite=strict,
        results_dir=tmp_path / "strict",
        benchmark_dir=benchmark_dir,
    )
    native = strict.model_copy(update={"name": "native", "comparison_mode": "native"})
    await execute(
        models=[candidate],
        suite=native,
        results_dir=tmp_path / "native",
        benchmark_dir=benchmark_dir,
    )
    assert observed[0] == {"temperature": 0}
    assert observed[1] == {"temperature": 0, "reasoning_effort": "high"}


@pytest.mark.anyio
async def test_malformed_provider_response_is_a_failure_with_raw_artifact(
    tmp_path, monkeypatch
):
    benchmark_dir = write_pack(tmp_path, [objective_test("malformed")])

    async def malformed(*args, **kwargs):
        return {"unexpected": "shape"}

    monkeypatch.setattr("modelgauntlet.engines.runner.complete", malformed)
    _, run_path = await execute(
        models=[model()],
        suite=suite(concurrency=1, retries=0),
        results_dir=tmp_path / "results",
        benchmark_dir=benchmark_dir,
    )
    record = read_results(run_path / "results.jsonl")[0]
    assert record.outcome.status == "failure"
    assert "unsupported provider response shape" in record.outcome.error_type
    assert record.outcome.output_path

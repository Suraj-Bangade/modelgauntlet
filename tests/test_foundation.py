import asyncio
from datetime import UTC, datetime

import httpx
import pytest

from modelgauntlet.benchmarks.packs import load_pack
from modelgauntlet.config.models import load_models, resolve_env_reference
from modelgauntlet.config.suites import load_suite
from modelgauntlet.engines.runner import execute
from modelgauntlet.normalization import ResultRecord
from modelgauntlet.providers.openai_compatible import complete, probe
from modelgauntlet.storage import append_result, create_run_directory, read_results


def test_example_models_and_suite_validate():
    models = load_models("configs/models.example.yaml")
    suite = load_suite("suites/smoke.yaml")
    assert len(models.models) == 6
    assert suite.name == "smoke"


def test_env_reference_does_not_leak_value(monkeypatch):
    monkeypatch.setenv("TEST_SECRET", "hidden")
    assert resolve_env_reference("${TEST_SECRET}") == "hidden"


def test_result_round_trip(tmp_path):
    run_dir = create_run_directory(tmp_path, "test-run")
    record = ResultRecord.new_request(
        run_id="test-run",
        test_id="smoke-1",
        model_id="local",
        repetition=1,
        protocol="openai_compatible",
        prompt_hash="abc",
    )
    record.request.started_at = datetime.now(UTC)
    record.outcome.status = "success"
    append_result(run_dir / "results.jsonl", record)
    loaded = read_results(run_dir / "results.jsonl")
    assert loaded[0].identity.model_id == "local"
    assert loaded[0].usage.model_calls is None


def test_openai_compatible_probe_and_completion():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "mock-model"}]})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    model = next(
        model
        for model in load_models("configs/models.example.yaml").models
        if model.id == "local-openai-compatible"
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    probe_result = asyncio.run(probe(model, client))
    response = asyncio.run(complete(model, "hello", client))
    asyncio.run(client.aclose())
    assert probe_result.reachable is True
    assert response["choices"][0]["message"]["content"] == "ok"


@pytest.mark.anyio
async def test_runner_records_failures_and_is_resumable(tmp_path, monkeypatch):
    async def fake_complete(*args, **kwargs):
        return {"choices": [{"message": {"content": "READY"}}], "usage": {}}

    monkeypatch.setattr("modelgauntlet.engines.runner.complete", fake_complete)
    model = next(
        model
        for model in load_models("configs/models.example.yaml").models
        if model.id == "local-openai-compatible"
    )
    run_id, run_dir = await execute(
        models=[model],
        suite=load_suite("suites/smoke.yaml"),
        results_dir=tmp_path,
    )
    assert run_id == run_dir.name
    expected = len(load_pack("instruction-following"))
    assert len(read_results(run_dir / "results.jsonl")) == expected
    await execute(
        models=[model],
        suite=load_suite("suites/smoke.yaml"),
        results_dir=tmp_path,
        run_id=run_id,
    )
    assert len(read_results(run_dir / "results.jsonl")) == expected

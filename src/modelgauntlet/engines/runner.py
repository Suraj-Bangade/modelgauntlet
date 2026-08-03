"""Portable prompt execution engine and resumable run state."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from modelgauntlet.benchmarks.packs import BenchmarkTest, load_pack
from modelgauntlet.config.models import ModelConfig
from modelgauntlet.config.suites import SuiteConfig
from modelgauntlet.environment import (
    deployment_fingerprints,
    fingerprint,
    model_snapshot,
    runtime_environment,
)
from modelgauntlet.judging import grade_objective
from modelgauntlet.normalization import ResultRecord
from modelgauntlet.providers.registry import complete
from modelgauntlet.storage import append_result, create_run_directory, materialize_run, read_results
from modelgauntlet.telemetry.dcgm import DcgmCollector


def _prompt_hash(prompt: str, system: str | None) -> str:
    value = f"{system or ''}\0{prompt}".encode()
    return hashlib.sha256(value).hexdigest()


def _text(response: dict[str, Any]) -> str:
    if "content" in response and isinstance(response["content"], list):
        return "".join(
            part.get("text", "") for part in response["content"] if isinstance(part, dict)
        )
    try:
        content = response["choices"][0]["message"]["content"]
        message = response["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("unsupported provider response shape") from exc
    if content is None and message.get("tool_calls"):
        return ""
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


def _estimate_cost(model: ModelConfig, input_tokens: int | None, output_tokens: int | None) -> float | None:
    if model.pricing is None or (input_tokens is None and output_tokens is None):
        return None
    input_cost = (input_tokens or 0) * (model.pricing.input_per_million or 0) / 1_000_000
    output_cost = (output_tokens or 0) * (model.pricing.output_per_million or 0) / 1_000_000
    return input_cost + output_cost


def _manifest(run_path: Path, suite: SuiteConfig, models: list[ModelConfig], tests: list[BenchmarkTest]) -> None:
    path = run_path / "run.json"
    environment = runtime_environment(suite.execution.concurrency)
    snapshots = [model_snapshot(model) for model in models]
    manifest = {
        "run_id": run_path.name,
        "suite": suite.model_dump(mode="json"),
        "model_ids": [model.id for model in models],
        "model_snapshots": snapshots,
        "deployment_fingerprints": deployment_fingerprints(snapshots),
        "test_ids": [test.id for test in tests],
        "runtime_environment": environment,
        "runtime_fingerprint": fingerprint(environment),
        "created_at": datetime.now(UTC).isoformat(),
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        comparable_fields = ("suite", "model_ids", "model_snapshots", "test_ids")
        if any(existing.get(field) != manifest[field] for field in comparable_fields):
            raise ValueError("cannot resume run with different suite, models, or tests")
        if (
            existing.get("runtime_fingerprint") is not None
            and existing["runtime_fingerprint"] != manifest["runtime_fingerprint"]
        ):
            raise ValueError("cannot resume run in a different runtime environment")
        return
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


async def _execute_cell(
    *,
    model: ModelConfig,
    test: BenchmarkTest,
    repetition: int,
    attempt: int,
    suite: SuiteConfig,
    run_path: Path,
    semaphore: asyncio.Semaphore,
) -> ResultRecord:
    record = ResultRecord.new_request(
        run_id=run_path.name,
        test_id=test.id,
        model_id=model.id,
        repetition=repetition,
        protocol=model.protocol,
        prompt_hash=_prompt_hash(test.prompt, test.system),
    )
    record.identity.attempt = attempt
    record.request.comparison_mode = suite.comparison_mode
    parameters = dict(suite.execution.common_parameters)
    if suite.comparison_mode == "native":
        parameters = {**model.default_parameters, **parameters}
    parameters.update(test.parameters)
    if test.tools:
        parameters["tools"] = test.tools
    record.request.parameters = parameters
    record.grading.category = test.category
    record.grading.difficulty = test.difficulty
    record.grading.available_points = test.points
    if model.deployment:
        record.deployment = record.deployment.model_copy(
            update=model.deployment.model_dump(exclude_none=True)
        )

    last_error: Exception | None = None
    async with semaphore:
        for retry in range(suite.execution.retries + 1):
            started = time.perf_counter()
            try:
                response = await asyncio.wait_for(
                    complete(
                        model,
                        test.prompt,
                        system=test.system,
                        parameters=parameters,
                    ),
                    timeout=suite.execution.timeout_seconds,
                )
                record.timing.total_ms = (time.perf_counter() - started) * 1000
                artifact = (
                    run_path
                    / "raw-artifacts"
                    / f"{model.id}-{test.id}-{repetition}-attempt-{attempt}.json"
                )
                artifact.write_text(
                    json.dumps({"response": response}, indent=2),
                    encoding="utf-8",
                )
                record.outcome.output_path = str(artifact)
                output = _text(response)
                artifact.write_text(
                    json.dumps({"response": response, "text": output}, indent=2),
                    encoding="utf-8",
                )
                grade = grade_objective(output, test.assertions, response)
                record.outcome.status = "success"
                record.grading.objective_score = grade.score
                record.grading.assertion_results = grade.details
                record.grading.grading_method = "objective" if grade.score is not None else "ungraded"
                record.grading.earned_points = (
                    test.points * grade.score if grade.score is not None else None
                )
                usage = response.get("usage", {})
                record.usage.client_requests = 1
                record.usage.provider_requests = retry + 1
                record.usage.model_calls = (
                    1
                    if model.protocol in {"openai", "anthropic", "openai_compatible", "ollama"}
                    else None
                )
                record.usage.retries = retry
                record.usage.input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
                record.usage.output_tokens = usage.get(
                    "completion_tokens", usage.get("output_tokens")
                )
                record.usage.estimated_cost_usd = _estimate_cost(
                    model, record.usage.input_tokens, record.usage.output_tokens
                )
                record.request.finished_at = datetime.now(UTC)
                return record
            except Exception as exc:  # noqa: BLE001 - providers surface heterogeneous errors
                last_error = exc
                if retry < suite.execution.retries:
                    await asyncio.sleep(min(2**retry, 5))
    record.outcome.status = "failure"
    record.outcome.error_type = f"{type(last_error).__name__}: {last_error}"
    record.usage.client_requests = 1
    record.usage.provider_requests = suite.execution.retries + 1
    record.usage.retries = suite.execution.retries
    record.grading.earned_points = 0 if test.assertions else None
    record.grading.grading_method = "objective" if test.assertions else "ungraded"
    record.request.finished_at = datetime.now(UTC)
    return record


async def execute(
    *,
    models: list[ModelConfig],
    suite: SuiteConfig,
    results_dir: str | Path = "results",
    run_id: str | None = None,
    benchmark_dir: str | Path = "benchmarks",
    skip_completed: bool = True,
    collect_dcgm: bool = False,
) -> tuple[str, Path]:
    """Run a model × test × repetition matrix, retaining successful work."""
    run_path = create_run_directory(results_dir, run_id)
    results_path = run_path / "results.jsonl"
    existing = read_results(results_path)
    successful = {
        (result.identity.model_id, result.identity.test_id, result.identity.repetition)
        for result in existing
        if result.outcome.status == "success"
    }
    attempts: dict[tuple[str, str, int], int] = {}
    for result in existing:
        key = (result.identity.model_id, result.identity.test_id, result.identity.repetition)
        attempts[key] = max(attempts.get(key, 0), result.identity.attempt)
    tests: list[BenchmarkTest] = []
    for selection in suite.tests:
        tests.extend(load_pack(selection.pack, benchmark_dir))
    if len({test.id for test in tests}) != len(tests):
        raise ValueError("test ids must be unique across a suite")
    _manifest(run_path, suite, models, tests)
    collector = DcgmCollector(run_path / "telemetry" / "dcgm.log") if collect_dcgm else None
    if collector:
        collector.start()
    semaphore = asyncio.Semaphore(suite.execution.concurrency)
    pending = []
    for model in models:
        for test in tests:
            for repetition in range(1, suite.execution.repetitions + 1):
                key = (model.id, test.id, repetition)
                if skip_completed and key in successful:
                    continue
                pending.append(
                    _execute_cell(
                        model=model,
                        test=test,
                        repetition=repetition,
                        attempt=attempts.get(key, 0) + 1,
                        suite=suite,
                        run_path=run_path,
                        semaphore=semaphore,
                    )
                )
    try:
        for record in await asyncio.gather(*pending):
            append_result(results_path, record)
    finally:
        if collector:
            collector.stop()
    materialize_run(run_path)
    return run_path.name, run_path

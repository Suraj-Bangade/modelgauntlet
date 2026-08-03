"""Inspect AI adapter using maintained Inspect Evals tasks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from modelgauntlet.config.models import resolve_model_secret
from modelgauntlet.engines.external import run_engine
from modelgauntlet.normalization import ResultRecord

from .base import (
    ADAPTER_PROTOCOL_VERSION,
    AdapterContext,
    AdapterRun,
    normalized_item_id,
)


def _inspect_model(context: AdapterContext) -> str:
    override = context.model.harness_models.get("inspect")
    if override:
        return override
    prefixes = {
        "openai": "openai",
        "anthropic": "anthropic",
        "ollama": "ollama",
        "openai_compatible": "openai",
        "openwebui": "openai",
        "custom_http": "openai",
    }
    prefix = prefixes.get(context.model.protocol)
    if prefix is None:
        raise ValueError(
            f"model {context.model.id} needs harness_models.inspect for protocol "
            f"{context.model.protocol}"
        )
    return f"{prefix}/{context.model.model}"


def _environment(context: AdapterContext) -> dict[str, str]:
    env = {}
    secret = resolve_model_secret(context.model)
    if context.model.protocol == "anthropic" and secret:
        env["ANTHROPIC_API_KEY"] = secret
    elif secret:
        env["OPENAI_API_KEY"] = secret
    if context.model.base_url and context.model.protocol != "anthropic":
        env["OPENAI_BASE_URL"] = context.model.base_url
    return env


def _inspect_executable(context: AdapterContext) -> str:
    if context.catalog.executable_env is None:
        return "inspect"
    executable = os.environ.get(context.catalog.executable_env)
    if not executable:
        raise RuntimeError(
            f"{context.selection.id} requires its isolated Inspect environment; "
            f"set {context.catalog.executable_env} to that environment's inspect executable"
        )
    return executable


def _verify_harness_version(context: AdapterContext, executable: str) -> None:
    if context.catalog.executable_env is None:
        try:
            installed = importlib.metadata.version(context.catalog.harness)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(
                f"{context.catalog.harness} is not installed; install ModelGauntlet's "
                "inspect extra"
            ) from exc
    else:
        python = str(Path(executable).with_name("python"))
        result = run_engine(
            python,
            [
                "-c",
                (
                    "import importlib.metadata as m;"
                    f"print(m.version({context.catalog.harness!r}))"
                ),
            ],
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"cannot verify {context.catalog.harness} in isolated environment"
            )
        installed = result.stdout.strip()
    if installed != context.catalog.harness_version:
        raise RuntimeError(
            f"{context.catalog.harness} version mismatch: expected "
            f"{context.catalog.harness_version}, found {installed}"
        )


def _score_value(value: Any, context: AdapterContext) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"c", "correct", "pass", "passed", "true"}:
            return 1.0
        if normalized in {"i", "incorrect", "fail", "failed", "false"}:
            return 0.0
        try:
            return float(normalized)
        except ValueError:
            return None
    if isinstance(value, dict):
        if context.catalog.metric_reducer != "mean_components":
            return None
        values = [_score_value(item, context) for item in value.values()]
        numeric = [item for item in values if item is not None]
        if len(numeric) != len(value) or not numeric:
            return None
        return sum(numeric) / len(numeric)
    return None


def _sample_score(
    context: AdapterContext, sample: dict[str, Any]
) -> tuple[float | None, str | None, str | None]:
    scores = sample.get("scores") or {}
    metric = context.catalog.primary_metric
    if metric == "__only__":
        if len(scores) != 1:
            return None, None, f"expected exactly one scorer, found {sorted(scores)}"
        metric, payload = next(iter(scores.items()))
    else:
        payload = scores.get(metric)
        if payload is None:
            return None, metric, f"required scorer is missing: {metric}"
    score = _score_value(payload.get("value"), context)
    if score is None or not math.isfinite(score):
        return None, metric, "scorer value is not a supported finite scalar"
    if not context.catalog.metric_min <= score <= context.catalog.metric_max:
        return None, metric, (
            f"scorer value {score} outside declared range "
            f"[{context.catalog.metric_min}, {context.catalog.metric_max}]"
        )
    normalized = (score - context.catalog.metric_min) / (
        context.catalog.metric_max - context.catalog.metric_min
    )
    return normalized, metric, None


def _usage(sample: dict[str, Any]) -> tuple[int | None, int | None]:
    usages = (sample.get("model_usage") or {}).values()
    input_tokens = sum(
        int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0) for usage in usages
    )
    usages = (sample.get("model_usage") or {}).values()
    output_tokens = sum(
        int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        for usage in usages
    )
    return input_tokens or None, output_tokens or None


def _official_settings(context: AdapterContext) -> bool:
    parameters = dict(context.selection.parameters)
    if context.catalog.release_parameter is not None:
        release = parameters.pop(
            context.catalog.release_parameter, context.selection.release
        )
        if str(release) != context.selection.release:
            return False
    return (
        context.selection.preset == "full"
        and context.selection.limit is None
        and context.selection.split is None
        and context.selection.task is None
        and not parameters
    )


def normalize_log(context: AdapterContext, log_path: Path) -> list[ResultRecord]:
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    records = []
    for sample in payload.get("samples") or []:
        item_id = normalized_item_id(context, str(sample.get("id")))
        epoch = int(sample.get("epoch") or 1)
        prompt = json.dumps(sample.get("input"), sort_keys=True, default=str)
        score, metric, grading_error = _sample_score(context, sample)
        error = sample.get("error")
        record = ResultRecord.new_request(
            run_id=context.run_path.name,
            test_id=f"{context.selection.id}:{item_id}",
            model_id=context.model.id,
            repetition=epoch,
            protocol="inspect",
            prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
        )
        record.request.parameters = {
            "benchmark_release": context.selection.release,
            "preset": context.selection.preset,
            **context.selection.parameters,
        }
        record.request.finished_at = datetime.now(UTC)
        record.identity.attempt = 1
        record.outcome.status = "failure" if error else ("success" if score is not None else "ungraded")
        record.outcome.error_type = json.dumps(error, default=str) if error else None
        record.outcome.output_path = str(log_path)
        category = (
            "agentic"
            if context.catalog.profile == "agent_system"
            else str(sample.get("metadata", {}).get("category") or context.selection.id)
        )
        record.grading.category = category
        record.grading.available_points = 1
        record.grading.earned_points = score
        record.grading.objective_score = score
        record.grading.grading_method = "verifier" if score is not None else "ungraded"
        record.grading.metric = metric
        record.grading.verifier = context.catalog.task
        record.grading.assertion_results = [
            {
                "inspect_scores": sample.get("scores"),
                "target": sample.get("target"),
                "normalization_error": grading_error,
            }
        ]
        input_tokens, output_tokens = _usage(sample)
        record.usage.input_tokens = input_tokens
        record.usage.output_tokens = output_tokens
        record.usage.model_calls = len(sample.get("model_usage") or {}) or None
        total_time = sample.get("total_time")
        record.timing.total_ms = float(total_time) * 1000 if total_time is not None else None
        record.benchmark.benchmark_id = context.selection.id
        record.benchmark.benchmark_release = context.selection.release
        record.benchmark.dataset_split = context.selection.split
        record.benchmark.item_id = item_id
        record.benchmark.harness = context.catalog.harness
        record.benchmark.harness_version = context.catalog.harness_version
        record.benchmark.source_url = context.catalog.source_url
        record.benchmark.official_settings = _official_settings(context)
        record.benchmark.aggregation = context.catalog.aggregation
        record.benchmark.aggregation_group = str(
            sample.get("metadata", {}).get("category")
            or sample.get("metadata", {}).get("task")
            or category
        )
        record.benchmark.benchmark_weight = context.selection.weight
        record.benchmark.profile = context.catalog.profile
        record.benchmark.adapter_name = "inspect"
        record.benchmark.adapter_protocol_version = ADAPTER_PROTOCOL_VERSION
        records.append(record)
    return records


class InspectAdapter:
    name = "inspect"
    protocol_version = ADAPTER_PROTOCOL_VERSION

    def execute(self, context: AdapterContext) -> AdapterRun:
        executable = _inspect_executable(context)
        _verify_harness_version(context, executable)
        output = (
            context.run_path
            / "raw-artifacts"
            / context.selection.id
            / context.model.id
        )
        output.mkdir(parents=True, exist_ok=True)
        args = [
            "eval",
            context.selection.task or context.catalog.task,
            "--model",
            _inspect_model(context),
            "--log-format",
            "json",
            "--log-dir",
            str(output),
            "--epochs",
            str(context.suite.execution.repetitions),
            "--max-connections",
            str(context.suite.execution.concurrency),
            "--temperature",
            str(context.suite.execution.common_parameters.get("temperature", 0)),
        ]
        if context.selection.limit is not None:
            args.extend(["--limit", str(context.selection.limit)])
        parameters = dict(context.selection.parameters)
        if context.selection.split is not None:
            if "split" in parameters and parameters["split"] != context.selection.split:
                raise ValueError("selection split conflicts with parameters.split")
            parameters["split"] = context.selection.split
        if context.catalog.release_parameter is not None:
            existing = parameters.get(context.catalog.release_parameter)
            if existing is not None and str(existing) != context.selection.release:
                raise ValueError("release parameter conflicts with selected catalog release")
            parameters[context.catalog.release_parameter] = context.selection.release
        for key, value in sorted(parameters.items()):
            encoded = json.dumps(value) if isinstance(value, (dict, list, bool)) else str(value)
            args.extend(["-T", f"{key}={encoded}"])
        result = run_engine(executable, args, env=_environment(context))
        (output / "stdout.log").write_text(result.stdout, encoding="utf-8")
        (output / "stderr.log").write_text(result.stderr, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(
                f"Inspect failed for {context.selection.id}/{context.model.id}; "
                f"see {output / 'stderr.log'}"
            )
        logs = sorted(output.glob("*.json"))
        if not logs:
            raise RuntimeError(f"Inspect produced no JSON logs in {output}")
        records = []
        expected_records = 0
        for log in logs:
            payload = json.loads(log.read_text(encoding="utf-8"))
            if payload.get("status") not in {None, "success"}:
                raise RuntimeError(
                    f"Inspect log is not successful: {log.name}={payload.get('status')}"
                )
            expected_records += int(
                (payload.get("results") or {}).get("total_samples")
                or len(payload.get("samples") or [])
            )
            records.extend(normalize_log(context, log))
        if len(records) != expected_records:
            raise RuntimeError(
                f"Inspect completion mismatch: expected {expected_records}, "
                f"found {len(records)}"
            )
        invalid = [
            record.identity.test_id
            for record in records
            if record.grading.earned_points is None
            and any(
                result.get("normalization_error")
                for result in record.grading.assertion_results
            )
        ]
        if invalid:
            raise RuntimeError(
                f"Inspect metric contract failed for {len(invalid)} item(s); "
                f"first={invalid[0]}"
            )
        return AdapterRun(
            protocol_version=self.protocol_version,
            adapter_name=self.name,
            adapter_version=context.catalog.harness_version,
            records=tuple(records),
            expected_records=expected_records,
            artifacts=tuple(str(log) for log in logs),
        )

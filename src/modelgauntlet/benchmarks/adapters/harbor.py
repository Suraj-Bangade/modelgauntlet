"""Harbor adapter for outcome-verified container tasks."""

from __future__ import annotations

import hashlib
import json
import math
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


def _reward(
    context: AdapterContext, payload: dict[str, Any]
) -> tuple[float | None, str | None]:
    rewards = payload.get("rewards") or payload.get("reward")
    if isinstance(rewards, (int, float)):
        if context.catalog.primary_metric != "__only__":
            return None, "named metric required but verifier returned a scalar"
        value = float(rewards)
    elif isinstance(rewards, dict):
        metric = context.catalog.primary_metric
        if metric == "__only__":
            if len(rewards) != 1:
                return None, f"expected one reward, found {sorted(rewards)}"
            only_value = next(iter(rewards.values()))
            if not isinstance(only_value, (int, float)):
                return None, "verifier reward is non-numeric"
            value = float(only_value)
        elif not isinstance(rewards.get(metric), (int, float)):
            return None, f"required reward is missing or non-numeric: {metric}"
        else:
            value = float(rewards[metric])
    else:
        return None, "verifier returned no reward"
    if not math.isfinite(value):
        return None, "verifier reward is not finite"
    if not context.catalog.metric_min <= value <= context.catalog.metric_max:
        return None, (
            f"reward {value} outside declared range "
            f"[{context.catalog.metric_min}, {context.catalog.metric_max}]"
        )
    return (
        (value - context.catalog.metric_min)
        / (context.catalog.metric_max - context.catalog.metric_min),
        None,
    )


def _duration_ms(payload: dict[str, Any]) -> float | None:
    if isinstance(payload.get("duration_seconds"), (int, float)):
        return float(payload["duration_seconds"]) * 1000
    try:
        started = datetime.fromisoformat(str(payload["started_at"]))
        finished = datetime.fromisoformat(str(payload["finished_at"]))
        return (finished - started).total_seconds() * 1000
    except (KeyError, TypeError, ValueError):
        return None


def _environment(context: AdapterContext) -> dict[str, str]:
    secret = resolve_model_secret(context.model)
    env = {}
    if context.model.protocol == "anthropic" and secret:
        env["ANTHROPIC_API_KEY"] = secret
    elif secret:
        env["OPENAI_API_KEY"] = secret
    if context.model.base_url and context.model.protocol != "anthropic":
        env["OPENAI_BASE_URL"] = context.model.base_url
    return env


def normalize_trial(context: AdapterContext, result_path: Path) -> ResultRecord:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    config_path = result_path.parent / "config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    )
    item_id = normalized_item_id(
        context,
        str(
            payload.get("task_name")
            or payload.get("task_id")
            or config.get("task", {}).get("name")
            or result_path.parent.name
        ),
    )
    attempt = int(payload.get("attempt") or config.get("trial", {}).get("attempt") or 1)
    reward, reward_error = _reward(context, payload)
    error = payload.get("exception") or payload.get("error")
    record = ResultRecord.new_request(
        run_id=context.run_path.name,
        test_id=f"{context.selection.id}:{item_id}",
        model_id=context.model.id,
        repetition=attempt,
        protocol="harbor",
        prompt_hash=hashlib.sha256(
            json.dumps(config, sort_keys=True, default=str).encode()
        ).hexdigest(),
    )
    record.request.parameters = {
        "benchmark_release": context.selection.release,
        "agent": context.selection.parameters.get("agent"),
        "preset": context.selection.preset,
    }
    record.request.finished_at = datetime.now(UTC)
    agent = str(context.selection.parameters["agent"])
    harness_model = context.model.harness_models.get("harbor", context.model.model)
    record.identity.subject_id = f"{agent}+{harness_model}"
    record.outcome.status = "failure" if error else ("success" if reward is not None else "ungraded")
    record.outcome.error_type = json.dumps(error, default=str) if error else None
    record.outcome.output_path = str(result_path.parent)
    record.grading.category = "agentic"
    record.grading.available_points = 1
    record.grading.earned_points = reward
    record.grading.objective_score = reward
    record.grading.grading_method = "verifier" if reward is not None else "ungraded"
    record.grading.metric = context.catalog.primary_metric
    record.grading.verifier = context.catalog.task
    record.grading.assertion_results = [
        {"harbor_rewards": payload.get("rewards"), "normalization_error": reward_error}
    ]
    record.timing.total_ms = _duration_ms(payload)
    record.benchmark.benchmark_id = context.selection.id
    record.benchmark.benchmark_release = context.selection.release
    record.benchmark.dataset_split = context.selection.split
    record.benchmark.item_id = item_id
    record.benchmark.harness = context.catalog.harness
    record.benchmark.harness_version = context.catalog.harness_version
    record.benchmark.source_url = context.catalog.source_url
    record.benchmark.official_settings = (
        context.selection.preset == "full"
        and context.selection.limit is None
        and context.selection.split is None
        and context.selection.task is None
        and not (set(context.selection.parameters) - {"agent"})
    )
    record.benchmark.aggregation = context.catalog.aggregation
    record.benchmark.aggregation_group = "agentic"
    record.benchmark.benchmark_weight = context.selection.weight
    record.benchmark.profile = context.catalog.profile
    record.benchmark.adapter_name = "harbor"
    record.benchmark.adapter_protocol_version = ADAPTER_PROTOCOL_VERSION
    return record


class HarborAdapter:
    name = "harbor"
    protocol_version = ADAPTER_PROTOCOL_VERSION

    def execute(self, context: AdapterContext) -> AdapterRun:
        agent = context.selection.parameters.get("agent")
        if not isinstance(agent, str) or not agent:
            raise ValueError(
                f"Harbor benchmark {context.selection.id} requires parameters.agent"
            )
        model = context.model.harness_models.get("harbor", context.model.model)
        version = run_engine("harbor", ["--version"])
        if version.returncode != 0:
            raise RuntimeError("Harbor is not installed or did not report its version")
        if context.catalog.harness_version not in version.stdout:
            raise RuntimeError(
                f"Harbor version mismatch: expected {context.catalog.harness_version}, "
                f"found {version.stdout.strip() or 'unknown'}"
            )
        output = (
            context.run_path
            / "raw-artifacts"
            / context.selection.id
            / context.model.id
        )
        output.mkdir(parents=True, exist_ok=True)
        job_name = f"{context.run_path.name}-{context.selection.id}-{context.model.id}"
        args = [
            "run",
            "--dataset",
            context.selection.task or context.catalog.task,
            "--agent",
            agent,
            "--model",
            model,
            "--n-attempts",
            str(context.suite.execution.repetitions),
            "--n-concurrent",
            str(context.suite.execution.concurrency),
            "--jobs-dir",
            str(output),
            "--job-name",
            job_name,
        ]
        if context.selection.limit is not None:
            raise ValueError(
                "Harbor selections do not support an unverified generic limit; "
                "use a pinned dataset split instead"
            )
        if context.selection.split is not None:
            raise ValueError(
                "Harbor split selection is not generic; pin the split in catalog.task"
            )
        result = run_engine("harbor", args, env=_environment(context))
        (output / "stdout.log").write_text(result.stdout, encoding="utf-8")
        (output / "stderr.log").write_text(result.stderr, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(
                f"Harbor failed for {context.selection.id}/{context.model.id}; "
                f"see {output / 'stderr.log'}"
            )
        result_files = [
            path
            for path in output.glob("**/result.json")
            if (path.parent / "config.json").exists() and path.parent != output
        ]
        job_summaries = []
        trial_results = []
        for path in result_files:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if "n_total_trials" in payload or "trial_results" in payload:
                job_summaries.append(payload)
            else:
                trial_results.append(path)
        if not trial_results:
            raise RuntimeError(f"Harbor produced no trial results in {output}")
        records = [normalize_trial(context, path) for path in sorted(trial_results)]
        expected_trials = sum(
            int(summary.get("n_total_trials") or 0) for summary in job_summaries
        )
        if expected_trials and expected_trials != len(records):
            raise RuntimeError(
                f"Harbor completion gate failed: expected {expected_trials} trials, "
                f"found {len(records)}"
            )
        incomplete = [
            record.benchmark.item_id
            for record in records
            if record.grading.earned_points is None and record.outcome.error_type is None
        ]
        if incomplete:
            raise RuntimeError(
                f"Harbor completion gate found unverified trials: {', '.join(incomplete)}"
            )
        audit = context.run_path / "agent-events.jsonl"
        with audit.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(
                    json.dumps(
                        {
                            "benchmark": context.selection.id,
                            "model_id": context.model.id,
                            "item_id": record.benchmark.item_id,
                            "status": record.outcome.status,
                            "reward": record.grading.earned_points,
                            "artifact": record.outcome.output_path,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        return AdapterRun(
            protocol_version=self.protocol_version,
            adapter_name=self.name,
            adapter_version=context.catalog.harness_version,
            records=tuple(records),
            expected_records=expected_trials or len(records),
            artifacts=tuple(str(path.parent) for path in trial_results),
        )

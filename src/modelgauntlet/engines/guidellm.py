"""GuideLLM serving benchmark integration boundary."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from modelgauntlet.config.models import ModelConfig, resolve_model_secret
from modelgauntlet.config.suites import ServingConfig, SuiteConfig
from modelgauntlet.environment import (
    deployment_fingerprints,
    fingerprint,
    model_snapshot,
    runtime_environment,
)
from modelgauntlet.normalization import ResultRecord
from modelgauntlet.storage import append_result, create_run_directory, materialize_run

from .external import run_engine


def benchmark(*args: str):
    return run_engine("guidellm", list(args))


def _metric_mean(metrics: dict, name: str) -> float | None:
    value = metrics.get(name)
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, dict):
        return None
    successful = value.get("successful", value)
    if isinstance(successful, (int, float)):
        return float(successful)
    if isinstance(successful, dict) and isinstance(successful.get("mean"), (int, float)):
        return float(successful["mean"])
    return None


def normalize_guidellm(
    run_path: Path,
    model: ModelConfig,
    suite: SuiteConfig,
    report_path: Path,
) -> list[ResultRecord]:
    if not report_path.exists():
        return []
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    benchmarks = payload.get("benchmarks") if isinstance(payload, dict) else None
    if isinstance(benchmarks, dict):
        benchmarks = benchmarks.get("benchmarks") or [benchmarks]
    if not isinstance(benchmarks, list):
        return []
    records = []
    for index, item in enumerate(benchmarks):
        metrics = item.get("metrics") or item.get("stats") or {}
        latency = _metric_mean(metrics, "request_latency")
        record = ResultRecord.new_request(
            run_id=run_path.name,
            test_id=f"guidellm:{index}",
            model_id=model.id,
            repetition=1,
            protocol="guidellm",
            prompt_hash=hashlib.sha256(
                json.dumps(suite.serving.model_dump(), sort_keys=True).encode()
            ).hexdigest(),
        )
        record.request.parameters = suite.serving.model_dump()
        record.request.finished_at = datetime.now(UTC)
        record.outcome.status = "success" if metrics else "ungraded"
        record.outcome.output_path = str(report_path)
        record.grading.category = "deployment"
        record.timing.total_ms = latency * 1000 if latency is not None else None
        record.timing.ttft_ms = _metric_mean(metrics, "time_to_first_token_ms")
        record.timing.tpot_ms = _metric_mean(metrics, "time_per_output_token_ms")
        record.serving.requests_per_second = _metric_mean(metrics, "requests_per_second")
        record.serving.output_tokens_per_second = _metric_mean(
            metrics, "output_tokens_per_second"
        )
        record.serving.concurrency = _metric_mean(metrics, "request_concurrency")
        if model.deployment:
            for field, value in model.deployment.model_dump().items():
                if hasattr(record.deployment, field):
                    setattr(record.deployment, field, value)
        record.benchmark.benchmark_id = "guidellm"
        record.benchmark.benchmark_release = "0.4.0"
        record.benchmark.item_id = str(index)
        record.benchmark.harness = "guidellm"
        record.benchmark.harness_version = "0.4.0"
        record.benchmark.source_url = "https://github.com/vllm-project/guidellm"
        record.benchmark.official_settings = True
        record.benchmark.profile = "deployment"
        record.benchmark.adapter_name = "guidellm"
        record.benchmark.adapter_protocol_version = 1
        records.append(record)
    return records


def run_profile(
    model: ModelConfig,
    profile: ServingConfig,
    output_dir: str | Path,
    *,
    seed: int = 42,
):
    """Run one endpoint in isolation and request authoritative GuideLLM outputs."""
    if not model.base_url:
        raise ValueError("GuideLLM requires an OpenAI-compatible base_url")
    version = run_engine("guidellm", ["--version"])
    if version.returncode != 0 or "0.4.0" not in version.stdout:
        raise RuntimeError(
            f"GuideLLM 0.4.0 is required; found {version.stdout.strip() or 'unknown'}"
        )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    backend = f"kind=openai_http,target={model.base_url},model={model.model}"
    args = [
        "run",
        "--backend",
        backend,
        "--profile",
        f"kind={profile.profile}",
        "--constraint",
        f"kind=max_duration,seconds={profile.duration_seconds}",
        "--data",
        (
            "kind=synthetic_text,"
            f"prompt_tokens={profile.prompt_tokens},output_tokens={profile.output_tokens}"
        ),
        "--seed",
        f"kind=static,value={seed}",
        "--output",
        f"kind=json,path={output / 'guidellm.json'}",
        "--output",
        f"kind=csv,path={output / 'guidellm.csv'}",
        "--output",
        f"kind=html,path={output / 'guidellm.html'}",
    ]
    secret = resolve_model_secret(model)
    env = {"OPENAI_API_KEY": secret} if secret else None
    return run_engine("guidellm", args, env=env)


def execute_suite(
    models: list[ModelConfig],
    suite: SuiteConfig,
    *,
    results_dir: str | Path = "results",
) -> tuple[str, Path]:
    """Run each deployment separately to avoid accidental GPU contention."""
    if suite.serving is None:
        raise ValueError("GuideLLM suite is missing serving configuration")
    run_path = create_run_directory(results_dir)
    environment = runtime_environment(suite.execution.concurrency)
    snapshots = [model_snapshot(model) for model in models]
    manifest = {
        "run_id": run_path.name,
        "engine": "guidellm",
        "suite": suite.model_dump(mode="json"),
        "model_ids": [model.id for model in models],
        "model_snapshots": snapshots,
        "deployment_fingerprints": deployment_fingerprints(snapshots),
        "runtime_environment": environment,
        "runtime_fingerprint": fingerprint(environment),
        "created_at": datetime.now(UTC).isoformat(),
        "executions": [],
    }
    failures = []
    for model in models:
        model_output = run_path / "raw-artifacts" / model.id
        result = run_profile(
            model,
            suite.serving,
            model_output,
            seed=suite.execution.random_seed,
        )
        (model_output / "stdout.log").write_text(result.stdout, encoding="utf-8")
        (model_output / "stderr.log").write_text(result.stderr, encoding="utf-8")
        manifest["executions"].append({"model_id": model.id, "returncode": result.returncode})
        if result.returncode != 0:
            failures.append(model.id)
        else:
            report_path = model_output / "guidellm.json"
            records = normalize_guidellm(run_path, model, suite, report_path)
            if not records:
                failures.append(model.id)
                manifest["executions"][-1]["error"] = "missing normalized GuideLLM benchmarks"
            for record in records:
                append_result(run_path / "results.jsonl", record)
    manifest["status"] = "partial" if failures else "success"
    manifest["finished_at"] = datetime.now(UTC).isoformat()
    (run_path / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    materialize_run(run_path)
    return run_path.name, run_path

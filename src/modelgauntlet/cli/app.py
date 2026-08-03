"""Command-line interface for modelgauntlet."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import typer

from modelgauntlet.analysis import benchmark_health, model_item_scores, paired_comparison
from modelgauntlet.benchmarks.catalog import load_catalog
from modelgauntlet.benchmarks.packs import load_pack
from modelgauntlet.config import SuiteConfig, load_models, load_suite
from modelgauntlet.config.models import ModelConfig
from modelgauntlet.engines.benchmark import execute_benchmarks
from modelgauntlet.engines.external import status as engine_status
from modelgauntlet.engines.guidellm import execute_suite as execute_guidellm
from modelgauntlet.engines.runner import execute
from modelgauntlet.judging.agent_harness import export_agent_tasks, import_agent_judgments
from modelgauntlet.judging.model_judge import judge_run
from modelgauntlet.providers.registry import probe
from modelgauntlet.reporting.reports import score_weights_for_run, write_report
from modelgauntlet.resources import packaged_path
from modelgauntlet.scoring import build_cross_run_scorecards
from modelgauntlet.storage import read_results
from modelgauntlet.telemetry.dcgm import sample as gpu_sample

app = typer.Typer(help="Run every model through the same gauntlet.")
models_app = typer.Typer(help="Inspect and validate model configurations.")
suites_app = typer.Typer(help="Inspect and validate benchmark suites.")
app.add_typer(models_app, name="models")
app.add_typer(suites_app, name="suites")


def _models_path(path: Path) -> Path:
    return path


def _suite_path(name_or_path: str) -> Path:
    candidate = Path(name_or_path)
    if candidate.exists():
        return candidate
    checkout_path = Path("suites") / f"{name_or_path}.yaml"
    return (
        checkout_path
        if checkout_path.exists()
        else packaged_path("suites", f"{name_or_path}.yaml")
    )


@app.command()
def init(directory: Path = typer.Option(Path("."), "--directory", "-d")) -> None:
    """Create the standard project directories and example configuration."""
    for relative in ("configs", "suites", "results", "reports"):
        (directory / relative).mkdir(parents=True, exist_ok=True)
    for relative in ("configs", "suites", "benchmarks"):
        checkout_source = Path(relative)
        source = checkout_source if checkout_source.exists() else packaged_path(relative)
        destination = directory / relative
        if source.exists() and source.resolve() != destination.resolve():
            shutil.copytree(source, destination, dirs_exist_ok=True)
    models = directory / "configs" / "models.example.yaml"
    if not models.exists():
        models.write_text(
            "models:\n"
            "  - id: local-openai-compatible\n"
            "    protocol: openai_compatible\n"
            "    base_url: http://localhost:8000/v1\n"
            "    model: served-model\n",
            encoding="utf-8",
        )
    typer.echo(f"Initialized modelgauntlet project in {directory.resolve()}")


@models_app.command("list")
def models_list(path: Path = typer.Option(Path("configs/models.yaml"), "--file", "-f")) -> None:
    """List configured model IDs and protocols."""
    try:
        config = load_models(_models_path(path))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    for model in config.models:
        typer.echo(f"{model.id}\t{model.protocol}\t{model.model}")


@models_app.command("validate")
def models_validate(path: Path = typer.Option(Path("configs/models.yaml"), "--file", "-f")) -> None:
    """Validate a models YAML file without exposing secrets."""
    try:
        config = load_models(_models_path(path))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Valid: {len(config.models)} model(s)")


@models_app.command("probe")
def models_probe(path: Path = typer.Option(Path("configs/models.yaml"), "--file", "-f")) -> None:
    """Probe configured endpoints for reachability and compatibility."""
    try:
        config = load_models(_models_path(path))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    results = asyncio.run(_probe_all(config.models))
    for result in results:
        typer.echo(json.dumps(result.model_dump(mode="json"), sort_keys=True))
    if any(not result.reachable for result in results):
        raise typer.Exit(code=1)


async def _probe_all(models: list[ModelConfig]):
    return await asyncio.gather(*(probe(model) for model in models))


@suites_app.command("validate")
def suites_validate(name_or_path: str = typer.Argument(...)) -> None:
    """Validate a suite YAML file."""
    try:
        suite = load_suite(_suite_path(name_or_path))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    try:
        tests = [test for selection in suite.tests for test in load_pack(selection.pack)]
        catalog = load_catalog(suite.benchmark_catalogs)
        for selection in suite.benchmarks:
            entry = catalog.resolve(selection.id, selection.release)
            if entry.adapter != selection.adapter:
                raise ValueError(f"catalog adapter mismatch for {selection.id}")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if len({test.id for test in tests}) != len(tests):
        raise typer.BadParameter("test ids must be unique across a suite")
    typer.echo(
        f"Valid: {suite.name} ({len(suite.tests)} pack(s), {len(tests)} local test(s), "
        f"{len(suite.benchmarks)} external benchmark(s))"
    )


@suites_app.command("list")
def suites_list(directory: Path = typer.Option(Path("suites"), "--directory", "-d")) -> None:
    """List suite files."""
    for path in sorted(directory.glob("*.yaml")):
        typer.echo(path.stem)


@app.command()
def doctor() -> None:
    """Check the local Python/runtime prerequisites."""
    checks = {
        "python": True,
        "httpx": _module_available("httpx"),
        "pydantic": _module_available("pydantic"),
        "pyyaml": _module_available("yaml"),
        "gpu_telemetry": bool(gpu_sample()),
    }
    for name, passed in checks.items():
        typer.echo(f"{'OK' if passed else 'MISSING'}\t{name}")
    for engine in engine_status():
        typer.echo(f"{'OK' if engine.installed else 'OPTIONAL'}\tengine:{engine.name}")
    required = {name: passed for name, passed in checks.items() if name != "gpu_telemetry"}
    if not all(required.values()):
        raise typer.Exit(code=1)


@app.command()
def run(
    models: str = typer.Option(..., "--models", help="Comma-separated model IDs."),
    suite: str = typer.Option(..., "--suite"),
    models_file: Path = typer.Option(Path("configs/models.yaml"), "--models-file"),
    results_dir: Path = typer.Option(Path("results"), "--results-dir"),
    no_judge: bool = typer.Option(False, "--no-judge"),
    dcgm: bool = typer.Option(False, "--dcgm", help="Collect local NVIDIA DCGM telemetry."),
    allow_privileged: bool = typer.Option(
        False,
        "--allow-privileged",
        help="Allow upstream benchmark sandboxes that require privileged containers.",
    ),
    allow_partial: bool = typer.Option(
        False,
        "--allow-partial",
        help="Return success even when an external benchmark run is partial.",
    ),
) -> None:
    """Execute a model × benchmark × repetition matrix."""
    config = load_models(_models_path(models_file))
    selected = _select_models(config.models, models)
    suite_config = load_suite(_suite_path(suite))
    if no_judge:
        suite_config.judging.enabled = False
    selected_judge = None
    agent_self_judge = False
    if suite_config.judging.enabled:
        if suite_config.judging.judge == "agent:self":
            agent_self_judge = True
        else:
            selected_judge = next(
                (model for model in config.models if model.id == suite_config.judging.judge),
                None,
            )
            if selected_judge is None:
                raise typer.BadParameter(
                    f"suite requires unknown judge model: {suite_config.judging.judge}"
                )
    if suite_config.engine == "guidellm":
        run_id, path = execute_guidellm(selected, suite_config, results_dir=results_dir)
    elif suite_config.engine == "benchmark":
        run_id, path = execute_benchmarks(
            selected,
            suite_config,
            results_dir=results_dir,
            allow_privileged=allow_privileged,
        )
    elif suite_config.engine == "core":
        run_id, path = asyncio.run(
            execute(
                models=selected,
                suite=suite_config,
                results_dir=results_dir,
                collect_dcgm=dcgm,
            )
        )
    else:
        raise typer.BadParameter(
            f"suite engine {suite_config.engine!r} must be invoked through its native task config"
        )
    if selected_judge is not None and suite_config.engine == "core":
        asyncio.run(
            judge_run(
                path,
                judge=selected_judge,
                repetitions=suite_config.judging.repetitions,
                seed=suite_config.execution.random_seed,
                pairwise=suite_config.judging.pairwise,
            )
        )
    agent_tasks = None
    if agent_self_judge and suite_config.engine == "core":
        agent_tasks = export_agent_tasks(
            path,
            pairwise=suite_config.judging.pairwise,
        )
    manifest = json.loads((path / "run.json").read_text(encoding="utf-8"))
    typer.echo(
        json.dumps(
            {
                "run_id": run_id,
                "path": str(path),
                "status": manifest.get("status"),
                "agent_judge_tasks": str(agent_tasks) if agent_tasks else None,
            }
        )
    )
    if manifest.get("status") == "partial" and not allow_partial:
        raise typer.Exit(code=2)


@app.command()
def resume(
    run_id: str,
    models_file: Path = typer.Option(Path("configs/models.yaml"), "--models-file"),
    suite: str | None = typer.Option(None, "--suite"),
    results_dir: Path = typer.Option(Path("results"), "--results-dir"),
    dcgm: bool = typer.Option(False, "--dcgm"),
) -> None:
    """Continue an interrupted run without repeating completed records."""
    config = load_models(_models_path(models_file))
    suite_config, model_ids = _resume_context(results_dir / run_id, suite)
    if suite_config.engine != "core":
        raise typer.BadParameter(
            f"{suite_config.engine} runs cannot be resumed in place; use rerun --all "
            "to create a new auditable run"
        )
    selected = (
        config.models if model_ids is None else [model for model in config.models if model.id in model_ids]
    )
    if model_ids is not None and {model.id for model in selected} != model_ids:
        missing = model_ids - {model.id for model in selected}
        raise typer.BadParameter(f"models required by run are missing: {', '.join(sorted(missing))}")
    run_key, path = asyncio.run(
        execute(
            models=selected,
            suite=suite_config,
            results_dir=results_dir,
            run_id=run_id,
            collect_dcgm=dcgm,
        )
    )
    typer.echo(json.dumps({"run_id": run_key, "path": str(path)}))


@app.command()
def rerun(
    run_id: str,
    models_file: Path = typer.Option(Path("configs/models.yaml"), "--models-file"),
    suite: str | None = typer.Option(None, "--suite"),
    results_dir: Path = typer.Option(Path("results"), "--results-dir"),
    failed_only: bool = typer.Option(True, "--failed-only/--all"),
    dcgm: bool = typer.Option(False, "--dcgm"),
    allow_privileged: bool = typer.Option(False, "--allow-privileged"),
    allow_partial: bool = typer.Option(False, "--allow-partial"),
) -> None:
    """Rerun a run, optionally retaining successful work."""
    config = load_models(_models_path(models_file))
    path = results_dir / run_id
    if not path.exists():
        raise typer.BadParameter(f"run does not exist: {run_id}")
    suite_config, model_ids = _resume_context(path, suite)
    selected = (
        config.models if model_ids is None else [model for model in config.models if model.id in model_ids]
    )
    if model_ids is not None and {model.id for model in selected} != model_ids:
        missing = model_ids - {model.id for model in selected}
        raise typer.BadParameter(f"models required by run are missing: {', '.join(sorted(missing))}")
    if suite_config.engine in {"benchmark", "guidellm"}:
        if failed_only:
            raise typer.BadParameter(
                f"{suite_config.engine} runs cannot safely rerun individual cells; use --all"
            )
        if suite_config.engine == "benchmark":
            run_key, new_path = execute_benchmarks(
                selected,
                suite_config,
                results_dir=results_dir,
                allow_privileged=allow_privileged,
            )
        else:
            run_key, new_path = execute_guidellm(
                selected, suite_config, results_dir=results_dir
            )
        manifest = json.loads((new_path / "run.json").read_text(encoding="utf-8"))
        typer.echo(
            json.dumps(
                {"run_id": run_key, "path": str(new_path), "status": manifest.get("status")}
            )
        )
        if manifest.get("status") == "partial" and not allow_partial:
            raise typer.Exit(code=2)
        return
    run_key, _ = asyncio.run(
        execute(
            models=selected,
            suite=suite_config,
            results_dir=results_dir,
            run_id=run_id,
            skip_completed=failed_only,
            collect_dcgm=dcgm,
        )
    )
    typer.echo(run_key)


@app.command()
def report(
    run_id: str,
    formats: str = typer.Option("html,markdown,json,csv", "--formats"),
    results_dir: Path = typer.Option(Path("results"), "--results-dir"),
) -> None:
    """Generate static reports for a completed run."""
    output = write_report(results_dir / run_id, set(formats.split(",")))
    typer.echo(str(output))


@app.command()
def analyze(
    run_id: str,
    results_dir: Path = typer.Option(Path("results"), "--results-dir"),
    output: Path | None = typer.Option(None, "--output"),
    profile: str = typer.Option("capability", "--profile"),
) -> None:
    """Analyze profile-specific uncertainty, coverage, saturation, and exposure."""
    if profile not in {"capability", "agent_system", "deployment"}:
        raise typer.BadParameter("profile must be capability, agent_system, or deployment")
    run_path = results_dir / run_id
    manifest = json.loads((run_path / "run.json").read_text(encoding="utf-8"))
    benchmark_profiles = {
        snapshot["id"]: snapshot["catalog"].get("profile")
        for snapshot in manifest.get("benchmark_snapshots", [])
    }
    expected = sum(
        adapter_run.get("expected_records") or 0
        for adapter_run in manifest.get("adapter_runs", [])
        if benchmark_profiles.get(adapter_run["benchmark_id"]) == profile
    )
    health = benchmark_health(
        read_results(run_path / "results.jsonl"),
        profile=profile,
        expected_records=expected or None,
    )
    encoded = json.dumps(health, indent=2)
    if output is not None:
        output.write_text(encoded + "\n", encoding="utf-8")
        typer.echo(str(output))
    else:
        typer.echo(encoded)


@app.command()
def compare(
    run_a: str,
    run_b: str,
    results_dir: Path = typer.Option(Path("results"), "--results-dir"),
    allow_environment_drift: bool = typer.Option(False, "--allow-environment-drift"),
) -> None:
    """Re-normalize and compare metrics from compatible historical runs."""
    from modelgauntlet.reporting.reports import summarize

    left_path = results_dir / run_a
    right_path = results_dir / run_b
    left_results = read_results(left_path / "results.jsonl")
    right_results = read_results(right_path / "results.jsonl")
    left_weights = score_weights_for_run(left_path)
    right_weights = score_weights_for_run(right_path)
    if left_weights != right_weights:
        raise typer.BadParameter("runs use different score-weight budgets")
    left = {
        row.get("subject_id") or row["model_id"]: row
        for row in summarize(left_results, left_weights)
    }
    right = {
        row.get("subject_id") or row["model_id"]: row
        for row in summarize(right_results, right_weights)
    }
    keys = {
        card["comparability_key"]
        for card in [*left.values(), *right.values()]
        if card.get("comparability_key")
    }
    if len(keys) > 1:
        raise typer.BadParameter(
            "runs are not apples-to-apples comparable: test inputs, parameters, or modes differ"
        )
    manifests = [
        json.loads((path / "run.json").read_text(encoding="utf-8"))
        for path in (left_path, right_path)
    ]
    if any(manifest.get("status") in {"running", "partial", "failed"} for manifest in manifests):
        raise typer.BadParameter("incomplete benchmark runs cannot be compared")
    environment_keys = {manifest.get("runtime_fingerprint") for manifest in manifests}
    environment_unknown = None in environment_keys
    environment_keys.discard(None)
    left_deployments = manifests[0].get("deployment_fingerprints", {})
    right_deployments = manifests[1].get("deployment_fingerprints", {})
    overlapping_subjects = set(left) & set(right)
    overlapping_models = {
        left[subject_id]["model_id"] for subject_id in overlapping_subjects
    } & {
        right[subject_id]["model_id"] for subject_id in overlapping_subjects
    }
    deployment_unknown = any(
        model_id not in left_deployments or model_id not in right_deployments
        for model_id in overlapping_models
    )
    deployment_drift = any(
        left_deployments.get(model_id) != right_deployments.get(model_id)
        for model_id in overlapping_models
        if model_id in left_deployments and model_id in right_deployments
    )
    environment_unknown = environment_unknown or deployment_unknown
    environment_drift = environment_unknown or deployment_drift or len(environment_keys) > 1
    if environment_drift and not allow_environment_drift:
        raise typer.BadParameter(
            "runtime environments differ or are unknown; use --allow-environment-drift "
            "to compare quality while suppressing serving scores"
        )
    cards = build_cross_run_scorecards(
        {
            run_a: left_results,
            run_b: right_results,
        },
        left_weights,
        include_serving=not environment_drift,
    )
    statistical_comparisons = {
        subject_id: paired_comparison(
            model_item_scores(left_results, subject_id),
            model_item_scores(right_results, subject_id),
        )
        for subject_id in sorted(overlapping_subjects)
    }
    typer.echo(
        json.dumps(
            {
                "runs": [run_a, run_b],
                "environment_drift": environment_drift,
                "environment_unknown": environment_unknown,
                "deployment_drift": deployment_drift,
                "serving_scores_suppressed": environment_drift,
                "statistical_comparisons": statistical_comparisons,
                "scorecards": cards,
            }
        )
    )


@app.command()
def judge(
    run_id: str,
    judge_model: str = typer.Option(..., "--judge"),
    models_file: Path = typer.Option(Path("configs/models.yaml"), "--models-file"),
    results_dir: Path = typer.Option(Path("results"), "--results-dir"),
    pairwise: bool = typer.Option(False, "--pairwise"),
) -> None:
    """Grade stored subjective outputs without rerunning candidate models."""
    if judge_model == "agent:self":
        target = export_agent_tasks(results_dir / run_id, pairwise=pairwise)
        typer.echo(
            json.dumps(
                {
                    "status": "awaiting_agent_judgments",
                    "tasks": str(target),
                    "next": (
                        "Write one JSONL response per task, then run "
                        f"modelgauntlet judge-import {run_id} --responses <file> --harness <name>"
                    ),
                }
            )
        )
        return
    config = load_models(_models_path(models_file))
    selected_judge = next((model for model in config.models if model.id == judge_model), None)
    if selected_judge is None:
        raise typer.BadParameter(f"unknown judge model: {judge_model}")
    target = asyncio.run(
        judge_run(results_dir / run_id, judge=selected_judge, pairwise=pairwise)
    )
    typer.echo(str(target))


@app.command("judge-import")
def judge_import(
    run_id: str,
    responses: Path = typer.Option(..., "--responses"),
    harness: str = typer.Option(..., "--harness"),
    harness_model: str | None = typer.Option(None, "--harness-model"),
    harness_version: str | None = typer.Option(None, "--harness-version"),
    allow_self_judge: bool = typer.Option(False, "--allow-self-judge"),
    results_dir: Path = typer.Option(Path("results"), "--results-dir"),
) -> None:
    """Import audited judgments produced by the active agent harness."""
    target = import_agent_judgments(
        results_dir / run_id,
        responses,
        harness=harness,
        harness_model=harness_model,
        harness_version=harness_version,
        allow_self_judge=allow_self_judge,
    )
    typer.echo(str(target))


def _select_models(models: list[ModelConfig], requested: str) -> list[ModelConfig]:
    wanted = {item.strip() for item in requested.split(",") if item.strip()}
    selected = [model for model in models if model.id in wanted]
    missing = wanted - {model.id for model in selected}
    if missing:
        raise typer.BadParameter(f"unknown model(s): {', '.join(sorted(missing))}")
    return selected


def _resume_context(run_path: Path, suite: str | None) -> tuple[SuiteConfig, set[str] | None]:
    manifest_path = run_path / "run.json"
    if not manifest_path.exists():
        if suite is None:
            raise typer.BadParameter("legacy run requires --suite")
        return load_suite(_suite_path(suite)), None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    suite_config = (
        load_suite(_suite_path(suite))
        if suite is not None
        else SuiteConfig.model_validate(manifest["suite"])
    )
    return suite_config, set(manifest["model_ids"])


def _module_available(name: str) -> bool:
    try:
        __import__(name)
    except ImportError:
        return False
    return True

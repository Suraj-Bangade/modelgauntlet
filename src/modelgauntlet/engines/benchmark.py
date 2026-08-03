"""Execute versioned external benchmark adapters."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from modelgauntlet.benchmarks.adapters import AdapterContext, get_adapter
from modelgauntlet.benchmarks.catalog import load_catalog
from modelgauntlet.config.models import ModelConfig
from modelgauntlet.config.suites import SuiteConfig
from modelgauntlet.environment import (
    deployment_fingerprints,
    fingerprint,
    model_snapshot,
    runtime_environment,
)
from modelgauntlet.storage import append_result, create_run_directory, materialize_run


def _catalog_snapshot(entry) -> dict:
    snapshot = entry.model_dump(mode="json")
    if entry.visibility == "private":
        snapshot["task"] = "<private>"
        snapshot["source_url"] = None
    return snapshot


def execute_benchmarks(
    models: list[ModelConfig],
    suite: SuiteConfig,
    *,
    results_dir: str | Path = "results",
    allow_privileged: bool = False,
) -> tuple[str, Path]:
    catalog = load_catalog(suite.benchmark_catalogs)
    privileged = [
        selection.id
        for selection in suite.benchmarks
        if catalog.resolve(selection.id, selection.release).requires_privileged_containers
    ]
    if privileged and not allow_privileged:
        raise ValueError(
            "benchmarks require privileged containers: "
            f"{', '.join(privileged)}; pass --allow-privileged after reviewing upstream code"
        )
    run_path = create_run_directory(results_dir)
    environment = runtime_environment(suite.execution.concurrency)
    snapshots = [model_snapshot(model) for model in models]
    selections = []
    for selection in suite.benchmarks:
        entry = catalog.resolve(selection.id, selection.release)
        if entry.adapter != selection.adapter:
            raise ValueError(
                f"catalog adapter mismatch for {selection.id}: "
                f"{entry.adapter} != {selection.adapter}"
            )
        if selection.task is not None and entry.visibility != "private":
            raise ValueError("public benchmark task overrides are not allowed")
        selection_snapshot = selection.model_dump(mode="json")
        if entry.visibility == "private" and selection_snapshot.get("task"):
            selection_snapshot["task"] = "<private>"
        selections.append(
            {**selection_snapshot, "catalog": _catalog_snapshot(entry)}
        )
    manifest = {
        "schema_version": 2,
        "run_id": run_path.name,
        "engine": "benchmark",
        "suite": suite.model_dump(mode="json"),
        "model_ids": [model.id for model in models],
        "model_snapshots": snapshots,
        "deployment_fingerprints": deployment_fingerprints(snapshots),
        "runtime_environment": environment,
        "runtime_fingerprint": fingerprint(environment),
        "benchmark_snapshots": selections,
        "created_at": datetime.now(UTC).isoformat(),
        "status": "running",
        "execution_errors": [],
        "adapter_runs": [],
    }
    manifest_path = run_path / "run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for selection in suite.benchmarks:
        entry = catalog.resolve(selection.id, selection.release)
        adapter = get_adapter(selection.adapter)
        for model in models:
            context = AdapterContext(
                run_path=run_path,
                model=model,
                suite=suite,
                selection=selection,
                catalog=entry,
            )
            try:
                adapter_run = adapter.execute(context)
                if adapter_run.protocol_version != adapter.protocol_version:
                    raise RuntimeError(
                        f"adapter envelope protocol mismatch: expected "
                        f"{adapter.protocol_version}, found {adapter_run.protocol_version}"
                    )
                if adapter_run.adapter_name != adapter.name:
                    raise RuntimeError(
                        f"adapter envelope identity mismatch: expected {adapter.name}, "
                        f"found {adapter_run.adapter_name}"
                    )
                records = adapter_run.records
                if not records:
                    raise RuntimeError("adapter returned no item-level records")
                if (
                    adapter_run.expected_records is not None
                    and adapter_run.expected_records != len(records)
                ):
                    raise RuntimeError(
                        f"adapter completion mismatch: expected "
                        f"{adapter_run.expected_records}, found {len(records)}"
                    )
                for record in records:
                    append_result(run_path / "results.jsonl", record)
                manifest["adapter_runs"].append(
                    {
                        "benchmark_id": selection.id,
                        "release": selection.release,
                        "model_id": model.id,
                        "protocol_version": adapter_run.protocol_version,
                        "adapter_name": adapter_run.adapter_name,
                        "adapter_version": adapter_run.adapter_version,
                        "expected_records": adapter_run.expected_records,
                        "observed_records": len(records),
                        "artifacts": list(adapter_run.artifacts),
                    }
                )
            except (OSError, RuntimeError, ValueError) as exc:
                manifest["execution_errors"].append(
                    {
                        "benchmark_id": selection.id,
                        "model_id": model.id,
                        "error": str(exc),
                    }
                )
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    manifest["status"] = "partial" if manifest["execution_errors"] else "success"
    manifest["finished_at"] = datetime.now(UTC).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    materialize_run(run_path)
    return run_path.name, run_path

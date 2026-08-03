"""Export/import bridge for judging by the agent operating the Skill."""

from __future__ import annotations

import json
import secrets
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

from modelgauntlet.benchmarks.packs import BenchmarkTest, load_pack
from modelgauntlet.scoring import latest_results
from modelgauntlet.storage import materialize_run, read_results


def _tests(manifest: dict[str, Any], benchmark_dir: str | Path) -> dict[str, BenchmarkTest]:
    loaded = {}
    for selection in manifest["suite"]["tests"]:
        for test in load_pack(selection["pack"], benchmark_dir):
            loaded[test.id] = test
    return loaded


def _identity(record) -> dict[str, Any]:
    return record.identity.model_dump()


def export_agent_tasks(
    run_path: str | Path,
    *,
    pairwise: bool = False,
    benchmark_dir: str | Path = "benchmarks",
) -> Path:
    """Export blinded tasks while keeping candidate mappings in a separate file."""
    path = Path(run_path)
    manifest = json.loads((path / "run.json").read_text(encoding="utf-8"))
    tests = _tests(manifest, benchmark_dir)
    records = latest_results(read_results(path / "results.jsonl"))
    tasks = []
    mappings = []
    subjective = []
    for record in records:
        test = tests.get(record.identity.test_id)
        if not test or not test.rubric or record.outcome.status != "success":
            continue
        artifact = json.loads(Path(record.outcome.output_path or "").read_text(encoding="utf-8"))
        task_id = secrets.token_hex(16)
        tasks.append(
            {
                "schema_version": 1,
                "task_id": task_id,
                "type": "absolute",
                "rubric": test.rubric,
                "task": test.prompt,
                "response": artifact["text"],
                "response_schema": {
                    "task_id": task_id,
                    "score": "number from 0 to 100",
                    "reason": "brief string",
                },
            }
        )
        mappings.append(
            {
                "task_id": task_id,
                "type": "absolute",
                "records": [_identity(record)],
                "points": test.points,
            }
        )
        subjective.append((record, test, artifact["text"]))
    if pairwise:
        grouped: dict[tuple[str, int], list[tuple[Any, BenchmarkTest, str]]] = defaultdict(list)
        for item in subjective:
            grouped[(item[0].identity.test_id, item[0].identity.repetition)].append(item)
        for items in grouped.values():
            for left, right in combinations(items, 2):
                if left[0].identity.model_id == right[0].identity.model_id:
                    continue
                task_id = secrets.token_hex(16)
                swapped = bool(secrets.randbelow(2))
                first, second = (right, left) if swapped else (left, right)
                tasks.append(
                    {
                        "schema_version": 1,
                        "task_id": task_id,
                        "type": "pairwise",
                        "rubric": first[1].rubric,
                        "task": first[1].prompt,
                        "response_a": first[2],
                        "response_b": second[2],
                        "response_schema": {
                            "task_id": task_id,
                            "winner": "A, B, or tie",
                            "reason": "brief string",
                        },
                    }
                )
                mappings.append(
                    {
                        "task_id": task_id,
                        "type": "pairwise",
                        "records": [_identity(first[0]), _identity(second[0])],
                        "points": first[1].points,
                    }
                )
    tasks_path = path / "agent-judge-tasks.jsonl"
    tasks_path.write_text(
        "".join(json.dumps(task, sort_keys=True) + "\n" for task in tasks),
        encoding="utf-8",
    )
    (path / ".agent-judge-map.json").write_text(
        json.dumps({"schema_version": 1, "tasks": mappings}, indent=2),
        encoding="utf-8",
    )
    return tasks_path


def _record_key(identity: dict[str, Any]) -> tuple[str, str, int, int]:
    return (
        identity["model_id"],
        identity["test_id"],
        identity["repetition"],
        identity.get("attempt", 1),
    )


def import_agent_judgments(
    run_path: str | Path,
    responses_path: str | Path,
    *,
    harness: str,
    harness_model: str | None = None,
    harness_version: str | None = None,
    allow_self_judge: bool = False,
) -> Path:
    """Validate agent-produced judgments and merge them with candidate records."""
    path = Path(run_path)
    manifest = json.loads((path / "run.json").read_text(encoding="utf-8"))
    mapping = json.loads((path / ".agent-judge-map.json").read_text(encoding="utf-8"))
    responses = {}
    with Path(responses_path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                response = json.loads(line)
                task_id = str(response["task_id"])
                if task_id in responses:
                    raise ValueError(f"duplicate judgment for task {task_id}")
                responses[task_id] = response
    expected = {task["task_id"] for task in mapping["tasks"]}
    if responses.keys() != expected:
        missing = expected - responses.keys()
        extra = responses.keys() - expected
        raise ValueError(f"judgment set mismatch; missing={sorted(missing)}, extra={sorted(extra)}")

    snapshots = {item["id"]: item for item in manifest.get("model_snapshots", [])}
    if harness_model and not allow_self_judge:
        judged_ids = {
            identity["model_id"]
            for task in mapping["tasks"]
            for identity in task["records"]
        }
        conflicts = [
            model_id
            for model_id in judged_ids
            if snapshots.get(model_id, {}).get("model") == harness_model
        ]
        if conflicts:
            raise ValueError(
                "agent judge matches candidate model; use --allow-self-judge to override"
            )

    records = read_results(path / "results.jsonl")
    indices = {
        (
            record.identity.model_id,
            record.identity.test_id,
            record.identity.repetition,
            record.identity.attempt,
        ): index
        for index, record in enumerate(records)
    }
    absolute: dict[int, list[float]] = defaultdict(list)
    pairwise: dict[int, list[float]] = defaultdict(list)
    points: dict[int, float] = {}
    audit = []
    for task in mapping["tasks"]:
        response = responses[task["task_id"]]
        record_indices = [indices[_record_key(identity)] for identity in task["records"]]
        if task["type"] == "absolute":
            score = float(response["score"])
            if not 0 <= score <= 100:
                raise ValueError("agent judge score must be from 0 to 100")
            absolute[record_indices[0]].append(score / 100)
        else:
            winner = str(response["winner"])
            if winner not in {"A", "B", "tie"}:
                raise ValueError("pairwise winner must be A, B, or tie")
            values = (1.0, 0.0) if winner == "A" else (0.0, 1.0)
            if winner == "tie":
                values = (0.5, 0.5)
            pairwise[record_indices[0]].append(values[0])
            pairwise[record_indices[1]].append(values[1])
        for index in record_indices:
            points[index] = float(task["points"])
        audit.append(
            {
                "task_id": task["task_id"],
                "type": task["type"],
                "candidate_records": task["records"],
                "response": response,
                "judge": {
                    "type": "agent_harness",
                    "harness": harness,
                    "model": harness_model,
                    "version": harness_version,
                    "identity_verification": "self-reported",
                },
            }
        )
    judge_id = f"agent:self:{harness}"
    for index in set(absolute) | set(pairwise):
        components = []
        details = {}
        if absolute[index]:
            components.append(mean(absolute[index]))
            details["agent_absolute_samples"] = absolute[index]
        if pairwise[index]:
            components.append(mean(pairwise[index]))
            details["agent_pairwise_samples"] = pairwise[index]
        record = records[index]
        record.grading.judge_score = mean(components)
        record.grading.judge_model = judge_id
        record.grading.judge_tokens = None
        record.grading.available_points = points[index]
        record.grading.earned_points = points[index] * record.grading.judge_score
        record.grading.grading_method = "judge"
        record.grading.assertion_results.append(details)

    temporary = path / "results.jsonl.tmp"
    temporary.write_text(
        "".join(record.model_dump_json() + "\n" for record in records),
        encoding="utf-8",
    )
    temporary.replace(path / "results.jsonl")
    audit_path = path / "judge-audit.jsonl"
    with audit_path.open("a", encoding="utf-8") as handle:
        for entry in audit:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
    materialize_run(path)
    return audit_path

"""Auditable, blind rubric grading of stored candidate responses."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from modelgauntlet.benchmarks.packs import BenchmarkTest, load_pack
from modelgauntlet.config.models import ModelConfig
from modelgauntlet.providers.registry import complete
from modelgauntlet.storage import materialize_run, read_results


def _judge_payload(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[-1].rsplit("```", 1)[0]
    payload = json.loads(stripped)
    score = float(payload["score"])
    if not 0 <= score <= 100:
        raise ValueError("judge score must be from 0 to 100")
    return {"score": score, "reason": str(payload.get("reason", ""))}


def _response_text(response: dict[str, Any]) -> str:
    content = response.get("content")
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content)
    return str(response["choices"][0]["message"]["content"])


def _pairwise_payload(text: str) -> dict[str, str]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[-1].rsplit("```", 1)[0]
    payload = json.loads(stripped)
    winner = str(payload["winner"])
    if winner not in {"A", "B", "tie"}:
        raise ValueError("pairwise winner must be A, B, or tie")
    return {"winner": winner, "reason": str(payload.get("reason", ""))}


async def judge_run(
    run_path: str | Path,
    *,
    judge: ModelConfig,
    repetitions: int = 3,
    benchmark_dir: str | Path = "benchmarks",
    seed: int = 42,
    pairwise: bool = False,
) -> Path:
    """Grade subjective records and atomically update their normalized grading."""
    path = Path(run_path)
    manifest = json.loads((path / "run.json").read_text(encoding="utf-8"))
    tests: dict[str, BenchmarkTest] = {}
    for selection in manifest["suite"]["tests"]:
        for test in load_pack(selection["pack"], benchmark_dir):
            tests[test.id] = test
    records = read_results(path / "results.jsonl")
    latest_indices: dict[tuple[str, str, int], int] = {}
    for index, record in enumerate(records):
        key = (record.identity.model_id, record.identity.test_id, record.identity.repetition)
        previous = latest_indices.get(key)
        if previous is None or records[previous].identity.attempt <= record.identity.attempt:
            latest_indices[key] = index
    audit_path = path / "judge-audit.jsonl"
    rng = random.Random(seed)
    audit_entries = []
    for index in latest_indices.values():
        record = records[index]
        test = tests.get(record.identity.test_id)
        if (
            test is None
            or not test.rubric
            or record.outcome.status != "success"
            or record.identity.model_id == judge.id
        ):
            continue
        artifact = json.loads(Path(record.outcome.output_path or "").read_text(encoding="utf-8"))
        candidate_text = artifact["text"]
        samples = []
        judge_tokens = 0
        for repetition in range(1, repetitions + 1):
            nonce = rng.randint(0, 2**31 - 1)
            prompt = (
                "You are grading an anonymous candidate response. "
                "Return only JSON with numeric score from 0 to 100 and a brief reason: "
                '{"score": 0, "reason": "..."}. Do not infer model identity.\n\n'
                f"RUBRIC:\n{test.rubric}\n\nTASK:\n{test.prompt}\n\n"
                f"CANDIDATE RESPONSE:\n{candidate_text}\n\nBLIND NONCE: {nonce}"
            )
            response = await complete(
                judge,
                prompt,
                parameters={"temperature": 0, "max_tokens": 512},
            )
            try:
                parsed = _judge_payload(_response_text(response))
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                audit_entries.append(
                    {
                        "run_id": path.name,
                        "test_id": test.id,
                        "candidate_record": record.identity.model_dump(),
                        "judge_model": judge.id,
                        "judge_repetition": repetition,
                        "error": f"{type(exc).__name__}: {exc}",
                        "created_at": datetime.now(UTC).isoformat(),
                    }
                )
                continue
            samples.append(parsed["score"])
            usage = response.get("usage", {})
            sample_tokens = (usage.get("input_tokens") or usage.get("prompt_tokens") or 0) + (
                usage.get("output_tokens") or usage.get("completion_tokens") or 0
            )
            judge_tokens += sample_tokens
            audit_entries.append(
                {
                    "run_id": path.name,
                    "test_id": test.id,
                    "candidate_record": record.identity.model_dump(),
                    "judge_model": judge.id,
                    "judge_repetition": repetition,
                    "score": parsed["score"],
                    "reason": parsed["reason"],
                    "judge_tokens": sample_tokens,
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
        if not samples:
            continue
        record.grading.judge_score = mean(samples) / 100
        record.grading.judge_model = judge.id
        record.grading.judge_tokens = judge_tokens
        record.grading.available_points = test.points
        record.grading.earned_points = test.points * record.grading.judge_score
        record.grading.grading_method = "judge"
        record.grading.assertion_results.append(
            {"judge_stddev": pstdev(samples) if len(samples) > 1 else 0, "samples": samples}
        )
    if pairwise:
        pairwise_points: dict[int, list[float]] = {}
        by_test: dict[tuple[str, int], list[int]] = {}
        for index in latest_indices.values():
            record = records[index]
            test = tests.get(record.identity.test_id)
            if (
                test
                and test.rubric
                and record.outcome.status == "success"
                and record.identity.model_id != judge.id
            ):
                by_test.setdefault((test.id, record.identity.repetition), []).append(index)
        for (test_id, _candidate_repetition), indices in by_test.items():
            test = tests[test_id]
            for left_index, right_index in combinations(indices, 2):
                left = records[left_index]
                right = records[right_index]
                if left.identity.model_id == right.identity.model_id:
                    continue
                left_text = json.loads(
                    Path(left.outcome.output_path or "").read_text(encoding="utf-8")
                )["text"]
                right_text = json.loads(
                    Path(right.outcome.output_path or "").read_text(encoding="utf-8")
                )["text"]
                for repetition in range(1, repetitions + 1):
                    swapped = bool(rng.getrandbits(1))
                    a_index, b_index = (
                        (right_index, left_index) if swapped else (left_index, right_index)
                    )
                    a_text, b_text = (right_text, left_text) if swapped else (left_text, right_text)
                    prompt = (
                        "Compare two anonymous responses. Return only JSON as "
                        '{"winner":"A|B|tie","reason":"..."}. Use tie only when genuinely '
                        "indistinguishable.\n\n"
                        f"RUBRIC:\n{test.rubric}\n\nTASK:\n{test.prompt}\n\n"
                        f"RESPONSE A:\n{a_text}\n\nRESPONSE B:\n{b_text}"
                    )
                    response = await complete(
                        judge,
                        prompt,
                        parameters={"temperature": 0, "max_tokens": 512},
                    )
                    try:
                        parsed = _pairwise_payload(_response_text(response))
                    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                        audit_entries.append(
                            {
                                "run_id": path.name,
                                "test_id": test_id,
                                "judge_model": judge.id,
                                "judge_repetition": repetition,
                                "type": "pairwise",
                                "error": f"{type(exc).__name__}: {exc}",
                                "created_at": datetime.now(UTC).isoformat(),
                            }
                        )
                        continue
                    usage = response.get("usage", {})
                    pair_judge_tokens = (
                        usage.get("input_tokens") or usage.get("prompt_tokens") or 0
                    ) + (usage.get("output_tokens") or usage.get("completion_tokens") or 0)
                    records[a_index].grading.judge_tokens = (
                        records[a_index].grading.judge_tokens or 0
                    ) + pair_judge_tokens
                    records[b_index].grading.judge_tokens = (
                        records[b_index].grading.judge_tokens or 0
                    ) + pair_judge_tokens
                    if parsed["winner"] == "tie":
                        a_points, b_points = 0.5, 0.5
                    elif parsed["winner"] == "A":
                        a_points, b_points = 1.0, 0.0
                    else:
                        a_points, b_points = 0.0, 1.0
                    pairwise_points.setdefault(a_index, []).append(a_points)
                    pairwise_points.setdefault(b_index, []).append(b_points)
                    audit_entries.append(
                        {
                            "run_id": path.name,
                            "test_id": test_id,
                            "judge_model": judge.id,
                            "judge_repetition": repetition,
                            "type": "pairwise",
                            "winner": parsed["winner"],
                            "reason": parsed["reason"],
                            "judge_tokens": pair_judge_tokens,
                            "created_at": datetime.now(UTC).isoformat(),
                        }
                    )
        for index, points in pairwise_points.items():
            record = records[index]
            pairwise_score = mean(points)
            absolute_score = record.grading.judge_score
            record.grading.judge_score = (
                mean([absolute_score, pairwise_score])
                if absolute_score is not None
                else pairwise_score
            )
            record.grading.earned_points = (
                (record.grading.available_points or 0) * record.grading.judge_score
            )
            record.grading.assertion_results.append(
                {"pairwise_score": pairwise_score, "pairwise_samples": points}
            )
    if audit_entries:
        with audit_path.open("a", encoding="utf-8") as handle:
            for entry in audit_entries:
                handle.write(json.dumps(entry, sort_keys=True) + "\n")
        temporary = path / "results.jsonl.tmp"
        temporary.write_text(
            "".join(record.model_dump_json() + "\n" for record in records),
            encoding="utf-8",
        )
        temporary.replace(path / "results.jsonl")
        materialize_run(path)
    return audit_path

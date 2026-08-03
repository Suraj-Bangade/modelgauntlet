"""Markdown, JSON, CSV, and HTML reports from normalized results."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from modelgauntlet.analysis import benchmark_health
from modelgauntlet.config.suites import ScoreWeights
from modelgauntlet.scoring import build_scorecards, latest_results
from modelgauntlet.storage import read_results


def summarize(results, weights: ScoreWeights | None = None):
    return build_scorecards(results, weights)


def score_weights_for_run(run_path: Path) -> ScoreWeights:
    manifest = run_path / "run.json"
    if not manifest.exists():
        return ScoreWeights()
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    return ScoreWeights.model_validate(payload.get("suite", {}).get("score_weights", {}))


def _record_rows(results):
    for record in latest_results(results):
        yield {
            "model_id": record.identity.model_id,
            "subject_id": record.identity.subject_id,
            "test_id": record.identity.test_id,
            "repetition": record.identity.repetition,
            "attempt": record.identity.attempt,
            "status": record.outcome.status,
            "category": record.grading.category,
            "profile": record.benchmark.profile,
            "metric": record.grading.metric,
            "objective_score": record.grading.objective_score,
            "judge_score": record.grading.judge_score,
            "earned_points": record.grading.earned_points,
            "available_points": record.grading.available_points,
            "total_ms": record.timing.total_ms,
            "input_tokens": record.usage.input_tokens,
            "output_tokens": record.usage.output_tokens,
            "cost_usd": record.usage.estimated_cost_usd,
            "error": record.outcome.error_type,
        }


def _judge_metadata(run_path: Path) -> list[dict]:
    audit_path = run_path / "judge-audit.jsonl"
    if not audit_path.exists():
        return []
    metadata = {}
    with audit_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            entry = json.loads(line)
            judge = entry.get("judge") or {
                "type": "model",
                "model": entry.get("judge_model"),
            }
            key = json.dumps(judge, sort_keys=True)
            metadata[key] = judge
    return list(metadata.values())


def write_report(run_dir: str | Path, formats: set[str] | None = None) -> Path:
    run_path = Path(run_dir)
    results = read_results(run_path / "results.jsonl")
    output = run_path / "reports"
    output.mkdir(exist_ok=True)
    formats = formats or {"markdown", "json", "csv", "html"}
    manifest_path = run_path / "run.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    if not results and manifest.get("engine") == "guidellm":
        executions = manifest.get("executions", [])
        lines = [f"# ModelGauntlet serving report: {run_path.name}", ""]
        for execution in executions:
            model_id = execution["model_id"]
            lines.append(
                f"- {model_id}: return code {execution['returncode']}; "
                f"GuideLLM HTML: ../raw-artifacts/{model_id}/guidellm.html"
            )
        (output / "executive-summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (output / "comparison.json").write_text(
            json.dumps(executions, indent=2), encoding="utf-8"
        )
        return output
    summary = summarize(results, score_weights_for_run(run_path))
    benchmark_profiles = {
        snapshot["id"]: snapshot["catalog"].get("profile")
        for snapshot in manifest.get("benchmark_snapshots", [])
    }
    expected_by_profile: dict[str, int] = {}
    for adapter_run in manifest.get("adapter_runs", []):
        profile = benchmark_profiles.get(adapter_run["benchmark_id"])
        expected = adapter_run.get("expected_records")
        if profile and expected is not None:
            expected_by_profile[profile] = expected_by_profile.get(profile, 0) + expected
    health = {
        "schema_version": 2,
        "profiles": {
            profile: benchmark_health(
                results,
                profile=profile,
                expected_records=expected_by_profile.get(profile),
            )
            for profile in ("capability", "agent_system", "deployment")
        },
    }
    runtime_fingerprint = manifest.get("runtime_fingerprint")
    judges = sorted(
        {
            record.grading.judge_model
            for record in latest_results(results)
            if record.grading.judge_model
        }
    )
    judge_metadata = _judge_metadata(run_path)
    deployment_keys = manifest.get("deployment_fingerprints", {})
    purpose = manifest.get("suite", {}).get("purpose")
    run_complete = manifest.get("status") not in {"running", "partial", "failed"}
    for card in summary:
        card["runtime_fingerprint"] = runtime_fingerprint
        card["deployment_fingerprint"] = deployment_keys.get(card["model_id"])
        card["judges"] = judges
        card["judge_metadata"] = judge_metadata
        card["purpose"] = purpose
        if purpose == "diagnostic" or not run_complete:
            card["normalized_score"] = None
            for profile in card["scorecards"].values():
                profile["publishable"] = False
    rows = list(_record_rows(results))
    if "json" in formats:
        (output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (output / "benchmark-health.json").write_text(
            json.dumps(health, indent=2), encoding="utf-8"
        )
    if "csv" in formats:
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys() if rows else ["model_id"])
            writer.writeheader()
            writer.writerows(rows)
    lines = [
        f"# ModelGauntlet report: {run_path.name}",
        "",
        "Scores are comparable only when the comparability keys match.",
        (
            "Purpose: diagnostic only; scores are not publishable benchmark claims."
            if purpose == "diagnostic"
            else (
                "Purpose: benchmark."
                if purpose == "benchmark"
                else "Purpose: legacy/unspecified; original score publication behavior retained."
            )
        ),
        f"Runtime fingerprint: {runtime_fingerprint or 'unknown'}",
        f"Judges: {', '.join(judges) if judges else 'none (objective grading only)'}",
        f"Judge metadata: {json.dumps(judge_metadata, sort_keys=True)}",
        "",
        "## Multidimensional scorecards",
        "",
    ]
    if manifest.get("execution_errors"):
        lines.extend(
            [
                "Run status: partial; all scorecards are non-publishable.",
                f"Execution errors: {json.dumps(manifest['execution_errors'], sort_keys=True)}",
                "",
            ]
        )
    for card in summary:
        label = card.get("subject_id") or card["model_id"]
        dimensions = ", ".join(
            f"{name}={score:.1f}" if score is not None else f"{name}=n/a"
            for name, score in card["dimensions"].items()
        )
        profiles = card["scorecards"]
        profile_text = ", ".join(
            f"{name}={profile['score']:.1f}"
            if profile.get("score") is not None
            else f"{name}=n/a"
            for name, profile in profiles.items()
        )
        headline = (
            f"{card['normalized_score']:.1f}"
            if card["normalized_score"] is not None
            else "withheld (incomplete coverage)"
        )
        lines.append(
            f"- **{label}**: headline={headline}; {profile_text}; "
            f"legacy dimensions: {dimensions}; graded coverage={card['coverage']:.1%}; "
            f"key={card['comparability_key']}"
        )
    lines.extend(
        [
            "",
            "## Benchmark health",
            "",
        ]
    )
    for profile, profile_health in health["profiles"].items():
        lines.append(
            f"- {profile}: unique items={profile_health['unique_items']}; "
            f"coverage={profile_health['coverage']['fraction']}; "
            f"public exposure={profile_health['exposure']['public_content_exposure']}"
        )
        for warning in profile_health["warnings"]:
            lines.append(f"  - Warning: {warning}")
    snapshots = manifest.get("benchmark_snapshots", [])
    if snapshots:
        card_lines = [
            f"# Benchmark card: {run_path.name}",
            "",
            "External data and harness code remain in their upstream projects.",
            "",
        ]
        for snapshot in snapshots:
            catalog = snapshot["catalog"]
            card_lines.extend(
                [
                    f"## {snapshot['id']} ({snapshot['release']})",
                    f"- Adapter: {snapshot['adapter']}",
                    f"- Harness: {catalog['harness']} {catalog['harness_version']}",
                    f"- Source: {catalog.get('source_url') or 'private'}",
                    f"- Profile: {catalog['profile']}",
                    f"- Aggregation: {catalog.get('aggregation', 'item_mean')}",
                    f"- Suite weight: {snapshot.get('weight', 1)}",
                    f"- Preset: {snapshot['preset']}",
                    (
                        "- Privileged containers: required"
                        if catalog.get("requires_privileged_containers")
                        else "- Privileged containers: no"
                    ),
                    "",
                ]
            )
        (output / "benchmark-card.md").write_text(
            "\n".join(card_lines), encoding="utf-8"
        )
    if "markdown" in formats:
        (output / "executive-summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if "html" in formats:
        body = "<br>".join(html.escape(line.replace("**", "")) for line in lines)
        failure_rows = [row for row in rows if row["status"] != "success"]
        (output / "technical-report.html").write_text(
            f"<html><body><pre>{body}</pre><p>Records: {len(rows)}; "
            f"failures: {len(failure_rows)}</p></body></html>",
            encoding="utf-8",
        )
        (output / "failures.html").write_text(
            "<html><body><pre>"
            + html.escape(json.dumps(failure_rows, indent=2))
            + "</pre></body></html>",
            encoding="utf-8",
        )
    return output

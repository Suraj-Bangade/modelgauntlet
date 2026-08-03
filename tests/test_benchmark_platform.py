import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest
import yaml

from modelgauntlet.analysis import benchmark_health, paired_comparison
from modelgauntlet.benchmarks.adapters import registry as adapter_registry
from modelgauntlet.benchmarks.adapters.base import (
    AdapterContext,
    AdapterRun,
    normalized_item_id,
)
from modelgauntlet.benchmarks.adapters.harbor import HarborAdapter, normalize_trial
from modelgauntlet.benchmarks.adapters.inspect import InspectAdapter, normalize_log
from modelgauntlet.benchmarks.adapters.registry import get_adapter
from modelgauntlet.benchmarks.catalog import CatalogEntry, load_catalog
from modelgauntlet.config.models import ModelConfig
from modelgauntlet.config.suites import BenchmarkSelection, ExecutionConfig, SuiteConfig
from modelgauntlet.engines.benchmark import execute_benchmarks
from modelgauntlet.normalization import ResultRecord
from modelgauntlet.scoring import build_scorecards


def model() -> ModelConfig:
    return ModelConfig(
        id="candidate",
        protocol="openai_compatible",
        model="mock",
        base_url="http://mock/v1",
        harness_models={"inspect": "openai/mock", "harbor": "openai/mock"},
    )


def context(tmp_path: Path, adapter: str, benchmark_id: str, profile: str) -> AdapterContext:
    selection = BenchmarkSelection(
        id=benchmark_id,
        adapter=adapter,
        release="pinned-release",
        preset="full",
        parameters={"agent": "terminus-2"} if adapter == "harbor" else {},
    )
    suite = SuiteConfig(
        name="external",
        purpose="benchmark",
        engine="benchmark",
        benchmarks=[selection],
        execution=ExecutionConfig(repetitions=1),
    )
    catalog = CatalogEntry(
        id=benchmark_id,
        release="pinned-release",
        adapter=adapter,
        task="official/task",
        harness="inspect-evals" if adapter == "inspect" else "harbor",
        harness_version="1.2.3",
        source_url="https://example.test/source",
        profile=profile,
        description="fixture",
    )
    run_path = tmp_path / "run"
    run_path.mkdir()
    return AdapterContext(run_path, model(), suite, selection, catalog)


def test_catalog_registers_pinned_objective_and_agent_benchmarks():
    catalog = load_catalog()
    assert catalog.by_id("ifeval").harness_version == "0.16.0"
    assert catalog.resolve("ifeval", "2-A").task == "inspect_evals/ifeval"
    assert catalog.by_id("livecodebench-pro").adapter == "inspect"
    assert catalog.by_id("terminal-bench").profile == "agent_system"
    with pytest.raises(KeyError, match="release"):
        catalog.resolve("ifeval", "unregistered")


def test_registry_rejects_incompatible_adapter_protocol(monkeypatch):
    class Incompatible:
        name = "broken"
        protocol_version = 999

    monkeypatch.setitem(adapter_registry._ADAPTERS, "broken", Incompatible())
    with pytest.raises(RuntimeError, match="protocol mismatch"):
        get_adapter("broken")


def test_inspect_log_is_normalized_with_item_provenance(tmp_path):
    ctx = context(tmp_path, "inspect", "ifeval", "capability")
    log = tmp_path / "inspect.json"
    log.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "id": "constraint-1",
                        "epoch": 1,
                        "input": "follow this",
                        "target": "yes",
                        "scores": {"accuracy": {"value": "C"}},
                        "model_usage": {"openai/mock": {"input_tokens": 10, "output_tokens": 2}},
                        "total_time": 0.5,
                    }
                ]
            }
        )
    )
    records = normalize_log(ctx, log)
    assert records[0].grading.earned_points == 1
    assert records[0].usage.input_tokens == 10
    assert records[0].benchmark.benchmark_release == "pinned-release"
    assert records[0].benchmark.official_settings is True


def test_inspect_adapter_returns_versioned_envelope(tmp_path, monkeypatch):
    ctx = context(tmp_path, "inspect", "ifeval", "capability")
    ctx = AdapterContext(
        ctx.run_path,
        ctx.model,
        ctx.suite,
        ctx.selection,
        ctx.catalog.model_copy(update={"release_parameter": "dataset_release"}),
    )
    monkeypatch.setattr(
        "modelgauntlet.benchmarks.adapters.inspect.importlib.metadata.version",
        lambda package: "1.2.3",
    )

    observed = {}

    def fake_run(name, args, **kwargs):
        observed["args"] = args
        output = Path(args[args.index("--log-dir") + 1])
        output.mkdir(parents=True, exist_ok=True)
        (output / "eval.json").write_text(
            json.dumps(
                {
                    "samples": [
                        {
                            "id": "one",
                            "scores": {"accuracy": {"value": 1}},
                        }
                    ]
                }
            )
        )
        return CompletedProcess([name, *args], 0, "", "")

    monkeypatch.setattr("modelgauntlet.benchmarks.adapters.inspect.run_engine", fake_run)
    run = InspectAdapter().execute(ctx)
    assert run.protocol_version == 1
    assert run.adapter_name == "inspect"
    assert run.expected_records == 1
    assert len(run.records) == 1
    assert "dataset_release=pinned-release" in observed["args"]


def test_harbor_trial_uses_verifier_reward_and_agent_profile(tmp_path):
    ctx = context(tmp_path, "harbor", "terminal-bench", "agent_system")
    trial = tmp_path / "trial"
    trial.mkdir()
    (trial / "config.json").write_text(json.dumps({"task": {"name": "repair-system"}}))
    result = trial / "result.json"
    result.write_text(json.dumps({"rewards": {"score": 0.75}, "duration_seconds": 4}))
    record = normalize_trial(ctx, result)
    assert record.grading.category == "agentic"
    assert record.grading.earned_points == 0.75
    assert record.grading.grading_method == "verifier"
    assert record.identity.subject_id == "terminus-2+openai/mock"
    assert record.timing.total_ms == 4000


def test_harbor_uses_declared_primary_reward_instead_of_averaging(tmp_path):
    ctx = context(tmp_path, "harbor", "terminal-bench", "agent_system")
    ctx = AdapterContext(
        ctx.run_path,
        ctx.model,
        ctx.suite,
        ctx.selection,
        ctx.catalog.model_copy(update={"primary_metric": "score"}),
    )
    trial = tmp_path / "metric-trial"
    trial.mkdir()
    (trial / "config.json").write_text("{}")
    result = trial / "result.json"
    result.write_text(json.dumps({"rewards": {"score": 0.25, "efficiency": 0.9}}))
    record = normalize_trial(ctx, result)
    assert record.grading.earned_points == 0.25
    assert record.grading.metric == "score"


def test_inspect_rejects_ambiguous_multiple_scorers(tmp_path):
    ctx = context(tmp_path, "inspect", "ifeval", "capability")
    log = tmp_path / "ambiguous.json"
    log.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "id": "one",
                        "scores": {
                            "accuracy": {"value": 1},
                            "style": {"value": 0},
                        },
                    }
                ]
            }
        )
    )
    record = normalize_log(ctx, log)[0]
    assert record.grading.earned_points is None
    assert record.outcome.status == "ungraded"
    assert "exactly one scorer" in record.grading.assertion_results[0]["normalization_error"]


def test_harbor_completion_gate_rejects_missing_trials(tmp_path, monkeypatch):
    ctx = context(tmp_path, "harbor", "terminal-bench", "agent_system")
    ctx.selection.parameters["agent"] = "terminus-2"

    def fake_run(name, args, **kwargs):
        if args == ["--version"]:
            return CompletedProcess([name, *args], 0, "harbor 1.2.3", "")
        jobs_dir = Path(args[args.index("--jobs-dir") + 1])
        job = jobs_dir / "job"
        trial = job / "trial"
        trial.mkdir(parents=True)
        (job / "config.json").write_text("{}")
        (job / "result.json").write_text(json.dumps({"n_total_trials": 2}))
        (trial / "config.json").write_text("{}")
        (trial / "result.json").write_text(json.dumps({"rewards": {"score": 1}}))
        return CompletedProcess([name, *args], 0, "", "")

    monkeypatch.setattr("modelgauntlet.benchmarks.adapters.harbor.run_engine", fake_run)
    with pytest.raises(RuntimeError, match="completion gate"):
        HarborAdapter().execute(ctx)


def _result(model_id: str, test_id: str, score: float, *, category: str = "reasoning"):
    record = ResultRecord.new_request(
        run_id="run",
        test_id=test_id,
        model_id=model_id,
        repetition=1,
        protocol="fixture",
        prompt_hash=test_id,
    )
    record.outcome.status = "success"
    record.grading.category = category
    record.grading.available_points = 1
    record.grading.earned_points = score
    record.grading.grading_method = "objective"
    return record


def test_score_profiles_do_not_inflate_missing_dimensions():
    capability = _result("model", "capability", 1)
    agent = _result("agent", "agent", 1, category="agentic")
    capability_card = build_scorecards([capability])[0]
    agent_card = build_scorecards([agent])[0]
    assert capability_card["scorecards"]["capability"]["publishable"] is True
    assert capability_card["scorecards"]["agent_system"]["score"] is None
    assert capability_card["normalized_score"] is None
    assert agent_card["scorecards"]["capability"]["score"] is None
    assert agent_card["scorecards"]["agent_system"]["score"] == 100


def test_agent_records_cannot_populate_deployment_profile():
    first = _result("model", "agent-a", 1, category="agentic")
    first.identity.subject_id = "agent-a+model"
    first.timing.total_ms = 1
    first.serving.output_tokens_per_second = 10_000
    second = _result("model", "agent-b", 0.5, category="agentic")
    second.identity.subject_id = "agent-b+model"
    second.timing.total_ms = 2
    second.serving.output_tokens_per_second = 5_000
    cards = build_scorecards([first, second])
    assert len(cards) == 2
    assert all(card["scorecards"]["deployment"]["score"] is None for card in cards)
    assert {card["subject_id"] for card in cards} == {"agent-a+model", "agent-b+model"}


def test_external_benchmarks_are_macro_averaged_instead_of_size_weighted():
    records = []
    for index in range(20):
        record = _result("model", f"large-{index}", 0)
        record.benchmark.benchmark_id = "large"
        records.append(record)
    small = _result("model", "small-1", 1)
    small.benchmark.benchmark_id = "small"
    records.append(small)
    card = build_scorecards(records)[0]
    assert card["scorecards"]["capability"]["score"] == 50


def test_category_macro_aggregation_balances_benchmark_categories():
    records = []
    for index in range(10):
        record = _result("model", f"common-{index}", 1)
        record.benchmark.benchmark_id = "macro"
        record.benchmark.aggregation = "category_macro"
        record.benchmark.aggregation_group = "common"
        records.append(record)
    rare = _result("model", "rare", 0)
    rare.benchmark.benchmark_id = "macro"
    rare.benchmark.aggregation = "category_macro"
    rare.benchmark.aggregation_group = "rare"
    records.append(rare)
    card = build_scorecards(records)[0]
    assert card["scorecards"]["capability"]["score"] == 50


def test_health_uses_unique_items_and_reports_paired_significance():
    records = []
    for index in range(30):
        records.extend(
            [
                _result("old", f"item-{index}", 0),
                _result("new", f"item-{index}", 1),
            ]
        )
    health = benchmark_health(records)
    assert health["unique_items"] == 30
    comparison = paired_comparison(
        {f"item-{index}": 0 for index in range(30)},
        {f"item-{index}": 1 for index in range(30)},
    )
    assert comparison["significant"] is True
    assert comparison["bootstrap_ci95"] == [1.0, 1.0]


def test_health_is_profile_specific_and_reports_planned_coverage_and_holm():
    records = []
    for index in range(30):
        for model_id, score in (("a", 0), ("b", 0.5), ("c", 1)):
            record = _result(model_id, f"item-{index}", score)
            records.append(record)
            repeated = record.model_copy(deep=True)
            repeated.identity.repetition = 2
            records.append(repeated)
    agent = _result("a", "agent-only", 1, category="agentic")
    records.append(agent)
    health = benchmark_health(records, profile="capability", expected_records=200)
    assert health["unique_items"] == 30
    assert health["coverage"]["observed_records"] == 180
    assert health["coverage"]["fraction"] == 0.9
    assert health["repeatability"]["repetitions"] == 2
    assert all(
        "holm_adjusted_p_value" in comparison
        for comparison in health["pairwise_comparisons"]
    )
    assert health["exposure"]["contamination_status"] == "not_measured"


def test_private_catalog_hides_item_ids(monkeypatch, tmp_path):
    private = tmp_path / "private.yaml"
    private.write_text(
        yaml.safe_dump(
            {
                "benchmarks": [
                    {
                        "id": "private-rotation",
                        "release": "2026-q3",
                        "adapter": "harbor",
                        "task": "secret-dataset",
                        "harness": "harbor",
                        "harness_version": "0.20.0",
                        "profile": "agent_system",
                        "description": "private",
                        "visibility": "private",
                        "public_item_ids": False,
                    }
                ]
            }
        )
    )
    monkeypatch.setenv("MODELGAUNTLET_PRIVATE_CATALOGS", str(private))
    entry = load_catalog().by_id("private-rotation")
    ctx = context(tmp_path, "harbor", "terminal-bench", "agent_system")
    private_ctx = AdapterContext(ctx.run_path, ctx.model, ctx.suite, ctx.selection, entry)
    assert normalized_item_id(private_ctx, "secret-item") != "secret-item"
    assert normalized_item_id(private_ctx, "secret-item") == normalized_item_id(
        private_ctx, "secret-item"
    )


def test_external_adapter_failure_is_durable_and_blocks_publication(tmp_path, monkeypatch):
    suite = SuiteConfig(
        name="failure",
        purpose="benchmark",
        engine="benchmark",
        benchmarks=[
            BenchmarkSelection(
                id="ifeval",
                adapter="inspect",
                release="2-A",
                preset="smoke",
                limit=1,
            )
        ],
    )

    class BrokenAdapter:
        def execute(self, context):
            raise RuntimeError("fixture failure")

    monkeypatch.setattr(
        "modelgauntlet.engines.benchmark.get_adapter", lambda name: BrokenAdapter()
    )
    _, run_path = execute_benchmarks([model()], suite, results_dir=tmp_path / "results")
    manifest = json.loads((run_path / "run.json").read_text())
    assert manifest["status"] == "partial"
    assert manifest["execution_errors"][0]["benchmark_id"] == "ifeval"
    assert "fixture failure" in manifest["execution_errors"][0]["error"]


def test_adapter_envelope_is_persisted_in_manifest(tmp_path, monkeypatch):
    suite = SuiteConfig(
        name="envelope",
        purpose="benchmark",
        engine="benchmark",
        benchmarks=[
            BenchmarkSelection(
                id="ifeval",
                adapter="inspect",
                release="2-A",
                preset="smoke",
                limit=1,
            )
        ],
    )

    class GoodAdapter:
        name = "inspect"
        protocol_version = 1

        def execute(self, context):
            record = _result(context.model.id, "ifeval:item", 1)
            record.identity.run_id = context.run_path.name
            return AdapterRun(1, "inspect", "0.16.0", (record,), 1, ("artifact",))

    monkeypatch.setattr(
        "modelgauntlet.engines.benchmark.get_adapter", lambda name: GoodAdapter()
    )
    _, run_path = execute_benchmarks([model()], suite, results_dir=tmp_path / "results")
    manifest = json.loads((run_path / "run.json").read_text())
    assert manifest["status"] == "success"
    assert manifest["adapter_runs"][0]["protocol_version"] == 1
    assert manifest["adapter_runs"][0]["expected_records"] == 1


def test_adapter_envelope_protocol_mismatch_makes_run_partial(tmp_path, monkeypatch):
    suite = SuiteConfig(
        name="bad-envelope",
        purpose="benchmark",
        engine="benchmark",
        benchmarks=[
            BenchmarkSelection(
                id="ifeval",
                adapter="inspect",
                release="2-A",
                preset="smoke",
                limit=1,
            )
        ],
    )

    class BadEnvelope:
        name = "inspect"
        protocol_version = 1

        def execute(self, context):
            return AdapterRun(99, "inspect", "0.16.0", (), 0)

    monkeypatch.setattr(
        "modelgauntlet.engines.benchmark.get_adapter", lambda name: BadEnvelope()
    )
    _, run_path = execute_benchmarks([model()], suite, results_dir=tmp_path / "results")
    manifest = json.loads((run_path / "run.json").read_text())
    assert manifest["status"] == "partial"
    assert "protocol mismatch" in manifest["execution_errors"][0]["error"]


def test_privileged_benchmarks_require_explicit_consent(tmp_path):
    suite = SuiteConfig(
        name="privileged",
        purpose="benchmark",
        engine="benchmark",
        benchmarks=[
            BenchmarkSelection(
                id="livecodebench-pro",
                adapter="inspect",
                release="inspect-evals-0.16.0",
            )
        ],
    )
    try:
        execute_benchmarks([model()], suite, results_dir=tmp_path)
    except ValueError as exc:
        assert "--allow-privileged" in str(exc)
    else:
        raise AssertionError("privileged benchmark ran without explicit consent")

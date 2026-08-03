import json

from typer.testing import CliRunner

from modelgauntlet.cli.app import app
from modelgauntlet.engines.external import EngineStatus
from modelgauntlet.normalization import ResultRecord
from modelgauntlet.storage import append_result, create_run_directory

runner = CliRunner()


def test_cli_run_and_report_end_to_end(tmp_path, monkeypatch):
    models = tmp_path / "models.yaml"
    models.write_text(
        "models:\n"
        "  - id: mock\n"
        "    protocol: openai_compatible\n"
        "    model: mock\n"
        "    base_url: http://mock/v1\n"
    )

    async def fake_complete(*args, **kwargs):
        prompt = args[1]
        outputs = {
            "Reply with exactly the word READY in uppercase, with no punctuation or explanation.": "READY",
            "Return the words in `amber cobalt jade silver` in reverse order, joined by a single pipe, lowercase, with no spaces.": "silver|jade|cobalt|amber",
        }
        return {
            "choices": [{"message": {"content": outputs.get(prompt, "")}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }

    monkeypatch.setattr("modelgauntlet.engines.runner.complete", fake_complete)
    result = runner.invoke(
        app,
        [
            "run",
            "--models",
            "mock",
            "--suite",
            "smoke",
            "--models-file",
            str(models),
            "--results-dir",
            str(tmp_path / "results"),
        ],
    )
    assert result.exit_code == 0, result.output
    run_id = __import__("json").loads(result.output)["run_id"]
    report = runner.invoke(
        app,
        ["report", run_id, "--results-dir", str(tmp_path / "results")],
    )
    assert report.exit_code == 0, report.output
    assert (tmp_path / "results" / run_id / "reports" / "comparison.json").exists()


def test_models_validate_rejects_duplicate_ids(tmp_path):
    models = tmp_path / "models.yaml"
    models.write_text(
        "models:\n"
        "  - {id: duplicate, protocol: openai, model: one}\n"
        "  - {id: duplicate, protocol: anthropic, model: two}\n"
    )
    result = runner.invoke(app, ["models", "validate", "--file", str(models)])
    assert result.exit_code != 0
    assert "unique" in result.output


def test_cli_lists_and_validates_shipped_configuration():
    suites = runner.invoke(app, ["suites", "list"])
    assert suites.exit_code == 0
    assert "comprehensive" in suites.output
    validated = runner.invoke(app, ["suites", "validate", "comprehensive"])
    assert validated.exit_code == 0
    assert "test(s)" in validated.output
    models = runner.invoke(
        app, ["models", "list", "--file", "configs/models.example.yaml"]
    )
    assert models.exit_code == 0
    assert "qwen-through-openwebui" in models.output


def test_doctor_distinguishes_required_and_optional_tools(monkeypatch):
    monkeypatch.setattr("modelgauntlet.cli.app.gpu_sample", list)
    monkeypatch.setattr(
        "modelgauntlet.cli.app.engine_status",
        lambda: [EngineStatus("promptfoo", False, None)],
    )
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "MISSING\tgpu_telemetry" in result.output
    assert "OPTIONAL\tengine:promptfoo" in result.output


def test_init_copies_a_runnable_starter_project(tmp_path):
    destination = tmp_path / "starter"
    result = runner.invoke(app, ["init", "--directory", str(destination)])
    assert result.exit_code == 0, result.output
    assert (destination / "suites" / "smoke.yaml").exists()
    assert (destination / "benchmarks" / "prompts" / "instruction-following.yaml").exists()
    assert (destination / "configs" / "models.example.yaml").exists()


def test_compare_renormalizes_runs_and_guards_environment_drift(tmp_path):
    results_dir = tmp_path / "results"
    for run_id, latency, environment in (("old", 200, "same"), ("new", 100, "same")):
        run_path = create_run_directory(results_dir, run_id)
        (run_path / "run.json").write_text(
            json.dumps(
                {
                    "runtime_fingerprint": environment,
                    "deployment_fingerprints": {"model": "same-deployment"},
                    "suite": {},
                }
            )
        )
        record = ResultRecord.new_request(
            run_id=run_id,
            test_id="test",
            model_id="model",
            repetition=1,
            protocol="openai_compatible",
            prompt_hash="same",
        )
        record.outcome.status = "success"
        record.grading.available_points = 10
        record.grading.earned_points = 10
        record.grading.grading_method = "objective"
        record.timing.total_ms = latency
        record.usage.input_tokens = 10
        record.usage.output_tokens = 10
        append_result(run_path / "results.jsonl", record)
    compared = runner.invoke(
        app, ["compare", "old", "new", "--results-dir", str(results_dir)]
    )
    assert compared.exit_code == 0, compared.output
    payload = json.loads(compared.output)
    cards = {card["model_id"]: card for card in payload["scorecards"]}
    assert cards["new/model"]["dimensions"]["serving_performance"] == 100
    assert cards["old/model"]["dimensions"]["serving_performance"] == 50

    manifest = results_dir / "new" / "run.json"
    manifest.write_text(
        json.dumps(
            {
                "runtime_fingerprint": "different",
                "deployment_fingerprints": {"model": "same-deployment"},
                "suite": {},
            }
        )
    )
    blocked = runner.invoke(
        app, ["compare", "old", "new", "--results-dir", str(results_dir)]
    )
    assert blocked.exit_code != 0
    allowed = runner.invoke(
        app,
        [
            "compare",
            "old",
            "new",
            "--results-dir",
            str(results_dir),
            "--allow-environment-drift",
        ],
    )
    assert allowed.exit_code == 0
    assert json.loads(allowed.output)["serving_scores_suppressed"] is True


def test_external_partial_run_requires_explicit_allow_partial(tmp_path, monkeypatch):
    models = tmp_path / "models.yaml"
    models.write_text(
        "models:\n"
        "  - id: mock\n"
        "    protocol: openai\n"
        "    model: mock\n"
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "name: external\n"
        "purpose: benchmark\n"
        "engine: benchmark\n"
        "benchmarks:\n"
        "  - id: ifeval\n"
        "    adapter: inspect\n"
        "    release: 2-A\n"
        "    preset: smoke\n"
        "    limit: 1\n"
    )

    def partial(models, suite, *, results_dir, **kwargs):
        path = create_run_directory(results_dir, "partial-run")
        (path / "run.json").write_text(json.dumps({"status": "partial"}))
        return "partial-run", path

    monkeypatch.setattr("modelgauntlet.cli.app.execute_benchmarks", partial)
    args = [
        "run",
        "--models",
        "mock",
        "--models-file",
        str(models),
        "--suite",
        str(suite),
        "--results-dir",
        str(tmp_path / "results"),
    ]
    blocked = runner.invoke(app, args)
    assert blocked.exit_code == 2
    assert json.loads(blocked.output)["status"] == "partial"
    allowed = runner.invoke(app, [*args, "--allow-partial"])
    assert allowed.exit_code == 0


def test_benchmark_resume_and_cell_rerun_are_rejected(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    run_path = create_run_directory(results_dir, "external")
    suite = {
        "name": "external",
        "purpose": "benchmark",
        "engine": "benchmark",
        "benchmarks": [
            {
                "id": "ifeval",
                "adapter": "inspect",
                "release": "2-A",
                "preset": "smoke",
                "limit": 1,
            }
        ],
    }
    (run_path / "run.json").write_text(
        json.dumps({"suite": suite, "model_ids": ["mock"]})
    )
    models = tmp_path / "models.yaml"
    models.write_text("models:\n  - {id: mock, protocol: openai, model: mock}\n")
    resumed = runner.invoke(
        app,
        [
            "resume",
            "external",
            "--models-file",
            str(models),
            "--results-dir",
            str(results_dir),
        ],
    )
    assert resumed.exit_code != 0
    assert "cannot be resumed in place" in resumed.output
    rerun = runner.invoke(
        app,
        [
            "rerun",
            "external",
            "--models-file",
            str(models),
            "--results-dir",
            str(results_dir),
        ],
    )
    assert rerun.exit_code != 0

    def replacement(models, suite, *, results_dir, **kwargs):
        path = create_run_directory(results_dir, "external-replacement")
        (path / "run.json").write_text(json.dumps({"status": "success"}))
        return "external-replacement", path

    monkeypatch.setattr("modelgauntlet.cli.app.execute_benchmarks", replacement)
    replaced = runner.invoke(
        app,
        [
            "rerun",
            "external",
            "--all",
            "--models-file",
            str(models),
            "--results-dir",
            str(results_dir),
        ],
    )
    assert replaced.exit_code == 0, replaced.output
    assert json.loads(replaced.output)["run_id"] == "external-replacement"

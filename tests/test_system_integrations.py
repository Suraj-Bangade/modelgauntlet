import json
from subprocess import CompletedProcess

import pytest

from modelgauntlet.config.models import ModelConfig
from modelgauntlet.config.suites import load_suite
from modelgauntlet.engines import external
from modelgauntlet.engines import guidellm as guidellm_engine
from modelgauntlet.engines import inspect as inspect_engine
from modelgauntlet.engines import promptfoo as promptfoo_engine
from modelgauntlet.scoring import build_scorecards
from modelgauntlet.storage import read_results
from modelgauntlet.telemetry import dcgm


def test_engine_status_and_execution(monkeypatch):
    monkeypatch.setattr(
        "modelgauntlet.engines.external.shutil.which",
        lambda name: f"/bin/{name}" if name == "promptfoo" else None,
    )
    statuses = {item.name: item for item in external.status()}
    assert statuses["promptfoo"].installed is True
    assert statuses["inspect"].installed is False

    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = command
        return CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr("modelgauntlet.engines.external.subprocess.run", fake_run)
    result = external.run_engine("promptfoo", ["eval", "-c", "config.yaml"])
    assert result.stdout == "ok"
    assert observed["command"][0] == "/bin/promptfoo"


def test_missing_engine_has_install_message(monkeypatch):
    monkeypatch.setattr("modelgauntlet.engines.external.shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="not installed"):
        external.run_engine("guidellm", [])


def test_gpu_sample_parses_nvidia_smi_and_preserves_unavailable(monkeypatch):
    monkeypatch.setattr("modelgauntlet.telemetry.dcgm.shutil.which", lambda name: "/bin/nvidia-smi")
    monkeypatch.setattr(
        "modelgauntlet.telemetry.dcgm.subprocess.run",
        lambda *args, **kwargs: CompletedProcess(
            args[0],
            0,
            stdout="0, 83, 12000, 440.5, 71\n1, 42, 8000, 300.0, 65\n",
            stderr="",
        ),
    )
    rows = dcgm.sample()
    assert rows[0]["utilization_gpu"] == "83"
    assert rows[1]["power_w"] == "300.0"

    monkeypatch.setattr("modelgauntlet.telemetry.dcgm.shutil.which", lambda name: None)
    assert dcgm.sample() == []


def test_optional_engine_wrappers_build_expected_commands(monkeypatch):
    calls = []

    def capture(name, args, **kwargs):
        calls.append((name, args))
        return CompletedProcess([name, *args], 0, "", "")

    monkeypatch.setattr("modelgauntlet.engines.promptfoo.run_engine", capture)
    monkeypatch.setattr("modelgauntlet.engines.inspect.run_engine", capture)
    monkeypatch.setattr("modelgauntlet.engines.guidellm.run_engine", capture)
    promptfoo_engine.evaluate("promptfoo.yaml", output="result.json")
    inspect_engine.evaluate("task.py", "--model", "mock")
    guidellm_engine.benchmark("--target", "http://localhost")
    assert calls[0] == (
        "promptfoo",
        ["eval", "-c", "promptfoo.yaml", "--output", "result.json"],
    )
    assert calls[1][0] == "inspect"
    assert calls[2][0] == "guidellm"


def test_dcgm_collector_starts_and_stops_raw_monitor(tmp_path, monkeypatch):
    class Process:
        def __init__(self):
            self.terminated = False

        def terminate(self):
            self.terminated = True

        def wait(self, timeout):
            return 0

    process = Process()
    observed = {}
    monkeypatch.setattr("modelgauntlet.telemetry.dcgm.shutil.which", lambda name: "/bin/dcgmi")

    def fake_popen(command, **kwargs):
        observed["command"] = command
        return process

    monkeypatch.setattr("modelgauntlet.telemetry.dcgm.subprocess.Popen", fake_popen)
    collector = dcgm.DcgmCollector(tmp_path / "dcgm.log", interval_ms=500)
    collector.start()
    collector.stop()
    assert observed["command"] == ["/bin/dcgmi", "dmon", "-d", "500"]
    assert process.terminated is True


def test_guidellm_suite_runs_endpoints_sequentially(tmp_path, monkeypatch):
    calls = []

    def fake_profile(model, profile, output_dir, **kwargs):
        calls.append(model.id)
        output_dir.mkdir(parents=True)
        (output_dir / "guidellm.json").write_text(
            json.dumps(
                {
                    "benchmarks": [
                        {
                            "metrics": {
                                "request_latency": {"successful": {"mean": 0.25}},
                                "output_tokens_per_second": {
                                    "successful": {"mean": 100 if model.id == "first" else 200}
                                },
                                "requests_per_second": {"successful": {"mean": 4}},
                            }
                        }
                    ]
                }
            )
        )
        return CompletedProcess(["guidellm"], 0, stdout="done", stderr="")

    monkeypatch.setattr("modelgauntlet.engines.guidellm.run_profile", fake_profile)
    models = [
        ModelConfig(
            id=model_id,
            protocol="openai_compatible",
            model=model_id,
            base_url=f"http://{model_id}/v1",
        )
        for model_id in ("first", "second")
    ]
    run_id, run_path = guidellm_engine.execute_suite(
        models, load_suite("suites/serving.yaml"), results_dir=tmp_path
    )
    assert run_id == run_path.name
    assert calls == ["first", "second"]
    assert (run_path / "raw-artifacts" / "first" / "stdout.log").read_text() == "done"
    records = read_results(run_path / "results.jsonl")
    assert len(records) == 2
    cards = {card["model_id"]: card for card in build_scorecards(records)}
    assert cards["second"]["scorecards"]["deployment"]["dimensions"]["throughput"] == 100

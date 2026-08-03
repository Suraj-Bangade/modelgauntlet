"""Opt-in, billable end-to-end checks for maintained external harnesses."""

import os

import pytest

from modelgauntlet.config.models import ModelConfig
from modelgauntlet.config.suites import BenchmarkSelection, SuiteConfig
from modelgauntlet.engines.benchmark import execute_benchmarks


@pytest.mark.live
@pytest.mark.skipif(
    os.environ.get("MODELGAUNTLET_RUN_LIVE") != "1",
    reason="set MODELGAUNTLET_RUN_LIVE=1 to run billable external evaluations",
)
def test_inspect_ifeval_adapter_end_to_end(tmp_path):
    model_name = os.environ["MODELGAUNTLET_LIVE_INSPECT_MODEL"]
    model = ModelConfig(
        id="live",
        protocol="openai",
        model=model_name.rsplit("/", 1)[-1],
        api_key_env="OPENAI_API_KEY",
        harness_models={"inspect": model_name},
    )
    suite = SuiteConfig(
        name="live-adapter",
        purpose="benchmark",
        engine="benchmark",
        benchmarks=[
            BenchmarkSelection(
                id="ifeval",
                adapter="inspect",
                release="2-A",
                preset="smoke",
                limit=2,
            )
        ],
    )
    _, run_path = execute_benchmarks([model], suite, results_dir=tmp_path)
    manifest = __import__("json").loads((run_path / "run.json").read_text())
    assert manifest["status"] == "success"
    assert (run_path / "results.jsonl").stat().st_size > 0

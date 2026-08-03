"""Benchmark suite configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PackSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pack: str


class BenchmarkSelection(BaseModel):
    """Pinned external benchmark executed by its maintained harness."""

    model_config = ConfigDict(extra="forbid")

    id: str
    adapter: Literal["inspect", "harbor"]
    release: str
    task: str | None = None
    split: str | None = None
    preset: Literal["smoke", "full"] = "full"
    limit: int | None = Field(default=None, ge=1)
    weight: float = Field(default=1, gt=0)
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def preset_matches_execution(self) -> BenchmarkSelection:
        if self.preset == "smoke" and self.limit is None:
            raise ValueError("smoke benchmark selections require a limit")
        if self.preset == "full" and self.limit is not None:
            raise ValueError("full benchmark selections cannot set a limit")
        return self


class ExecutionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repetitions: int = Field(default=1, ge=1)
    concurrency: int = Field(default=1, ge=1)
    timeout_seconds: int = Field(default=300, ge=1)
    random_seed: int = 42
    retries: int = Field(default=1, ge=0, le=10)
    common_parameters: dict[str, Any] = Field(default_factory=dict)


class JudgingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    judge: str | None = None
    pairwise: bool = False
    blind: bool = True
    repetitions: int = Field(default=1, ge=1)


class ScoreWeights(BaseModel):
    """Point budget for independently reported comparison dimensions."""

    model_config = ConfigDict(extra="forbid")

    quality: float = Field(default=50, ge=0)
    reliability: float = Field(default=20, ge=0)
    efficiency: float = Field(default=15, ge=0)
    serving_performance: float = Field(default=15, ge=0)
    agent_effectiveness: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def total_must_be_100(self) -> ScoreWeights:
        if abs(sum(self.model_dump().values()) - 100) > 1e-9:
            raise ValueError("score weights must total 100 points")
        return self


class ServingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: Literal["sweep", "synchronous", "concurrent", "throughput", "constant", "poisson"] = (
        "sweep"
    )
    duration_seconds: int = Field(default=30, ge=1)
    prompt_tokens: int = Field(default=256, ge=1)
    output_tokens: int = Field(default=128, ge=1)


class SuiteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    version: str = "1"
    purpose: Literal["diagnostic", "benchmark"] = "diagnostic"
    engine: Literal["core", "guidellm", "promptfoo", "inspect", "benchmark"] = "core"
    comparison_mode: Literal["strict", "native"] = "strict"
    tests: list[PackSelection] = Field(default_factory=list)
    benchmarks: list[BenchmarkSelection] = Field(default_factory=list)
    benchmark_catalogs: list[str] = Field(default_factory=list)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    judging: JudgingConfig = Field(default_factory=JudgingConfig)
    score_weights: ScoreWeights = Field(default_factory=ScoreWeights)
    serving: ServingConfig | None = None

    @model_validator(mode="after")
    def engine_requirements(self) -> SuiteConfig:
        if self.engine != "guidellm" and not self.tests and not self.benchmarks:
            raise ValueError("suite requires local tests or external benchmarks")
        if self.engine == "guidellm" and self.serving is None:
            raise ValueError("guidellm suites require serving configuration")
        if self.engine == "benchmark" and not self.benchmarks:
            raise ValueError("benchmark suites require external benchmark selections")
        return self


def load_suite(path: str | Path) -> SuiteConfig:
    source = Path(path)
    with source.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return SuiteConfig.model_validate(payload)

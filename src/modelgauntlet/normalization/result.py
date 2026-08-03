"""Canonical normalized result records."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Identity(BaseModel):
    run_id: str
    test_id: str
    model_id: str
    repetition: int
    attempt: int = 1
    subject_id: str | None = None


class RequestInfo(BaseModel):
    protocol: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    prompt_hash: str
    started_at: datetime
    finished_at: datetime | None = None
    comparison_mode: Literal["strict", "native"] = "strict"


class Usage(BaseModel):
    client_requests: int | None = None
    provider_requests: int | None = None
    model_calls: int | None = None
    tool_calls: int | None = None
    retries: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_input_tokens: int | None = None
    estimated_cost_usd: float | None = None


class Timing(BaseModel):
    total_ms: float | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None


class ServingMetrics(BaseModel):
    requests_per_second: float | None = None
    output_tokens_per_second: float | None = None
    concurrency: float | None = None


class Outcome(BaseModel):
    status: Literal["success", "failure", "ungraded", "skipped"]
    output_path: str | None = None
    error_type: str | None = None


class Grading(BaseModel):
    objective_score: float | None = None
    judge_score: float | None = None
    judge_model: str | None = None
    judge_tokens: int | None = None
    category: str | None = None
    difficulty: int | None = None
    available_points: float | None = None
    earned_points: float | None = None
    grading_method: Literal["objective", "judge", "hybrid", "verifier", "ungraded"] = (
        "ungraded"
    )
    metric: str | None = None
    verifier: str | None = None
    assertion_results: list[dict[str, Any]] = Field(default_factory=list)


class DeploymentInfo(BaseModel):
    engine: str | None = None
    engine_version: str | None = None
    hardware: str | None = None
    quantization: str | None = None
    gpu_count: int | None = None
    tensor_parallel: int | None = None
    max_context: int | None = None


class BenchmarkProvenance(BaseModel):
    benchmark_id: str | None = None
    benchmark_release: str | None = None
    dataset_split: str | None = None
    item_id: str | None = None
    harness: str | None = None
    harness_version: str | None = None
    source_url: str | None = None
    official_settings: bool = False
    aggregation: Literal["item_mean", "category_macro"] = "item_mean"
    aggregation_group: str | None = None
    benchmark_weight: float = 1
    profile: Literal["capability", "agent_system", "deployment"] | None = None
    adapter_name: str | None = None
    adapter_protocol_version: int | None = None


class ResultRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    identity: Identity
    request: RequestInfo
    usage: Usage = Field(default_factory=Usage)
    timing: Timing = Field(default_factory=Timing)
    serving: ServingMetrics = Field(default_factory=ServingMetrics)
    outcome: Outcome
    grading: Grading = Field(default_factory=Grading)
    deployment: DeploymentInfo = Field(default_factory=DeploymentInfo)
    benchmark: BenchmarkProvenance = Field(default_factory=BenchmarkProvenance)

    @classmethod
    def new_request(
        cls,
        *,
        run_id: str,
        test_id: str,
        model_id: str,
        repetition: int,
        protocol: str,
        prompt_hash: str,
    ) -> ResultRecord:
        return cls(
            identity=Identity(
                run_id=run_id,
                test_id=test_id,
                model_id=model_id,
                repetition=repetition,
            ),
            request=RequestInfo(
                protocol=protocol,
                prompt_hash=prompt_hash,
                started_at=datetime.now(UTC),
            ),
            outcome=Outcome(status="skipped"),
        )

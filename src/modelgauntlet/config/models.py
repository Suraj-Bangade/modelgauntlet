"""Configuration models and environment-variable secret resolution."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Protocol = Literal[
    "openai",
    "anthropic",
    "openai_compatible",
    "ollama",
    "openwebui",
    "custom_http",
    "litellm",
]

_ENV_PATTERN = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


class Capabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chat: bool = True
    tools: bool = False
    streaming: bool = False
    usage: bool = False


class Deployment(BaseModel):
    model_config = ConfigDict(extra="allow")

    engine: str | None = None
    engine_version: str | None = None
    hardware: str | None = None
    gpu_count: int | None = Field(default=None, ge=1)
    quantization: str | None = None
    tensor_parallel: int | None = Field(default=None, ge=1)
    max_context: int | None = Field(default=None, ge=1)


class Pricing(BaseModel):
    """Optional USD pricing used for comparable cost accounting."""

    model_config = ConfigDict(extra="forbid")

    input_per_million: float | None = Field(default=None, ge=0)
    output_per_million: float | None = Field(default=None, ge=0)
    cached_input_per_million: float | None = Field(default=None, ge=0)


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    protocol: Protocol
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    capabilities: Capabilities = Field(default_factory=Capabilities)
    deployment: Deployment | None = None
    pricing: Pricing | None = None
    default_parameters: dict[str, Any] = Field(default_factory=dict)
    harness_models: dict[str, str] = Field(default_factory=dict)
    request_template: dict[str, Any] | None = None
    response_path: str | None = None
    header_env: dict[str, str] = Field(default_factory=dict)

    @field_validator("model")
    @classmethod
    def model_must_not_be_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model must not be empty")
        return value

    @field_validator("api_key_env")
    @classmethod
    def api_key_env_must_be_a_name(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError("api_key_env must be an environment variable name")
        return value

    @model_validator(mode="after")
    def protocol_requirements(self) -> ModelConfig:
        if self.protocol in {"openai_compatible", "openwebui"} and not self.base_url:
            raise ValueError(f"{self.protocol} requires base_url")
        if self.protocol == "custom_http" and (
            not self.base_url or self.request_template is None
        ):
            raise ValueError("custom_http requires base_url and request_template")
        return self


class ModelsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[ModelConfig]

    @field_validator("models")
    @classmethod
    def ids_must_be_unique(cls, value: list[ModelConfig]) -> list[ModelConfig]:
        ids = [model.id for model in value]
        if len(ids) != len(set(ids)):
            raise ValueError("model ids must be unique")
        return value


def resolve_env_reference(value: str, *, required: bool = True) -> str | None:
    """Resolve exactly one ${ENV_VAR} reference without accepting raw secrets."""
    match = _ENV_PATTERN.fullmatch(value)
    if not match:
        return value
    resolved = os.getenv(match.group(1))
    if resolved is None and required:
        raise ValueError(f"environment variable {match.group(1)!r} is not set")
    return resolved


def load_models(path: str | Path) -> ModelsFile:
    """Load and validate a models YAML file."""
    source = Path(path)
    with source.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return ModelsFile.model_validate(payload)


def resolve_model_secret(model: ModelConfig) -> str | None:
    """Resolve a configured API key reference, if present."""
    if model.api_key_env is None:
        return None
    return resolve_env_reference(f"${{{model.api_key_env}}}")

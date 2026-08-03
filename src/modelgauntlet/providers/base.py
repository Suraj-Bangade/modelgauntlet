"""Provider protocol and probe result types."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel

from modelgauntlet.config.models import ModelConfig


class ProbeResult(BaseModel):
    model_id: str
    reachable: bool
    authentication: bool | None = None
    streaming: bool | None = None
    tools: bool | None = None
    usage: bool | None = None
    error: str | None = None


class Provider(Protocol):
    async def probe(self, model: ModelConfig) -> ProbeResult:
        ...

    async def complete(self, model: ModelConfig, prompt: str) -> dict[str, Any]:
        ...

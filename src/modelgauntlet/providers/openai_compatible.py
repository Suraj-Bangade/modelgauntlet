"""Minimal OpenAI-compatible provider used by foundation probes."""

from __future__ import annotations

from typing import Any

import httpx

from modelgauntlet.config.models import ModelConfig, resolve_model_secret

from .base import ProbeResult


def _headers(model: ModelConfig) -> dict[str, str]:
    key = resolve_model_secret(model)
    return {"Authorization": f"Bearer {key}"} if key else {}


async def probe(model: ModelConfig, client: httpx.AsyncClient | None = None) -> ProbeResult:
    if not model.base_url:
        return ProbeResult(
            model_id=model.id,
            reachable=False,
            error="base_url is required for this protocol",
        )
    endpoint = model.base_url.rstrip("/") + "/models"
    own_client = client is None
    client = client or httpx.AsyncClient(timeout=10)
    try:
        response = await client.get(endpoint, headers=_headers(model))
        authenticated = response.status_code not in {401, 403}
        return ProbeResult(
            model_id=model.id,
            reachable=True,
            authentication=authenticated,
            streaming=None,
            tools=None,
            usage=None,
            error=None if response.is_success else f"HTTP {response.status_code}",
        )
    except (httpx.HTTPError, ValueError) as exc:
        return ProbeResult(model_id=model.id, reachable=False, error=str(exc))
    finally:
        if own_client:
            await client.aclose()


async def complete(
    model: ModelConfig,
    prompt: str,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    payload = {"model": model.model, "messages": [{"role": "user", "content": prompt}]}
    return await request(model, payload, client=client)


async def request(
    model: ModelConfig,
    payload: dict[str, Any],
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Send a raw chat-completions payload through the adapter."""
    if not model.base_url:
        raise ValueError("base_url is required for an OpenAI-compatible model")
    endpoint = model.base_url.rstrip("/") + "/chat/completions"
    own_client = client is None
    client = client or httpx.AsyncClient(timeout=300)
    try:
        response = await client.post(endpoint, headers=_headers(model), json=payload)
        response.raise_for_status()
        return response.json()
    finally:
        if own_client:
            await client.aclose()

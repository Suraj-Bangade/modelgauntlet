"""Protocol adapter registry with a common chat-completion shape."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from modelgauntlet.config.models import ModelConfig, resolve_env_reference, resolve_model_secret

from . import openai_compatible


def _openai_model(model: ModelConfig) -> ModelConfig:
    """Map protocols with OpenAI-compatible gateways to the common adapter."""
    if model.protocol == "openai" and not model.base_url:
        return model.model_copy(update={"base_url": "https://api.openai.com/v1"})
    if model.protocol == "ollama" and not model.base_url:
        return model.model_copy(update={"base_url": "http://localhost:11434/v1"})
    if model.protocol == "ollama" and model.base_url and not model.base_url.endswith("/v1"):
        return model.model_copy(update={"base_url": model.base_url.rstrip("/") + "/v1"})
    if model.protocol == "openwebui" and model.base_url:
        base = model.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/api"
        return model.model_copy(update={"base_url": base})
    return model


async def complete(
    model: ModelConfig,
    prompt: str,
    *,
    system: str | None = None,
    parameters: dict[str, Any] | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Complete through the protocol adapter and return the provider payload."""
    if model.protocol == "anthropic":
        return await _anthropic_complete(model, prompt, system, parameters, client)
    if model.protocol == "custom_http":
        return await _custom_http_complete(model, prompt, system, parameters, client)
    if model.protocol == "litellm":
        return await _litellm_complete(model, prompt, system, parameters)
    if model.protocol in {"openai", "openai_compatible", "ollama", "openwebui"}:
        mapped = _openai_model(model)
        payload = {
            "model": resolve_env_reference(mapped.model, required=False) or mapped.model,
            "messages": ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": prompt}],
            **(parameters or {}),
        }
        return await openai_compatible.request(mapped, payload, client=client)
    raise NotImplementedError(f"protocol adapter not yet available: {model.protocol}")


async def probe(model: ModelConfig, client: httpx.AsyncClient | None = None):
    if model.protocol == "anthropic":
        return await _anthropic_probe(model, client)
    if model.protocol == "custom_http":
        return await _custom_http_probe(model, client)
    if model.protocol == "litellm":
        return openai_compatible.ProbeResult(
            model_id=model.id,
            reachable=True,
            error="LiteLLM is probed on first completion",
        )
    if model.protocol in {"openai", "openai_compatible", "ollama", "openwebui"}:
        return await openai_compatible.probe(_openai_model(model), client)
    return openai_compatible.ProbeResult(
        model_id=model.id,
        reachable=False,
        error=f"protocol adapter not yet available: {model.protocol}",
    )


async def _anthropic_complete(
    model: ModelConfig,
    prompt: str,
    system: str | None,
    parameters: dict[str, Any] | None,
    client: httpx.AsyncClient | None,
) -> dict[str, Any]:
    endpoint = (model.base_url or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
    headers = {
        "x-api-key": resolve_model_secret(model) or "",
        "anthropic-version": "2023-06-01",
    }
    native_parameters = dict(parameters or {})
    tools = native_parameters.pop("tools", None)
    if tools:
        native_parameters["tools"] = [
            {
                "name": tool["function"]["name"],
                "description": tool["function"].get("description", ""),
                "input_schema": tool["function"]["parameters"],
            }
            for tool in tools
        ]
    payload = {
        "model": resolve_env_reference(model.model, required=False) or model.model,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}],
        **native_parameters,
    }
    if system:
        payload["system"] = system
    own_client = client is None
    client = client or httpx.AsyncClient(timeout=300)
    try:
        response = await client.post(endpoint, headers=headers, json=payload)
        response.raise_for_status()
        return response.json()
    finally:
        if own_client:
            await client.aclose()


async def _anthropic_probe(model: ModelConfig, client: httpx.AsyncClient | None):
    endpoint = (model.base_url or "https://api.anthropic.com").rstrip("/") + "/v1/models"
    own_client = client is None
    client = client or httpx.AsyncClient(timeout=10)
    try:
        response = await client.get(
            endpoint,
            headers={"x-api-key": resolve_model_secret(model) or "", "anthropic-version": "2023-06-01"},
        )
        return openai_compatible.ProbeResult(
            model_id=model.id,
            reachable=True,
            authentication=response.status_code not in {401, 403},
            streaming=None,
            tools=None,
            usage=None,
            error=None if response.is_success else f"HTTP {response.status_code}",
        )
    except (httpx.HTTPError, ValueError) as exc:
        return openai_compatible.ProbeResult(model_id=model.id, reachable=False, error=str(exc))
    finally:
        if own_client:
            await client.aclose()


def _template(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, str):
        for name, replacement in replacements.items():
            value = value.replace(f"${{{name}}}", replacement)
        return value
    if isinstance(value, list):
        return [_template(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: _template(item, replacements) for key, item in value.items()}
    return value


def _custom_headers(model: ModelConfig) -> dict[str, str]:
    headers = {}
    for name, env_name in model.header_env.items():
        value = os.getenv(env_name)
        if value is None:
            raise ValueError(f"environment variable {env_name!r} is not set")
        headers[name] = value
    secret = resolve_model_secret(model)
    if secret:
        headers.setdefault("Authorization", f"Bearer {secret}")
    return headers


async def _custom_http_complete(
    model: ModelConfig,
    prompt: str,
    system: str | None,
    parameters: dict[str, Any] | None,
    client: httpx.AsyncClient | None,
) -> dict[str, Any]:
    if not model.base_url or model.request_template is None:
        raise ValueError("custom_http requires base_url and request_template")
    replacements = {
        "model": resolve_env_reference(model.model, required=False) or model.model,
        "prompt": prompt,
        "system": system or "",
        "parameters_json": json.dumps(parameters or {}),
    }
    payload = _template(model.request_template, replacements)
    own_client = client is None
    client = client or httpx.AsyncClient(timeout=300)
    try:
        response = await client.post(model.base_url, headers=_custom_headers(model), json=payload)
        response.raise_for_status()
        body = response.json()
    finally:
        if own_client:
            await client.aclose()
    value = body
    if model.response_path:
        for component in model.response_path.split("."):
            value = value[int(component)] if isinstance(value, list) else value[component]
    return {
        "choices": [{"message": {"role": "assistant", "content": str(value)}}],
        "usage": body.get("usage", {}) if isinstance(body, dict) else {},
        "_raw": body,
    }


async def _custom_http_probe(model: ModelConfig, client: httpx.AsyncClient | None):
    if not model.base_url:
        return openai_compatible.ProbeResult(
            model_id=model.id, reachable=False, error="custom_http requires base_url"
        )
    own_client = client is None
    client = client or httpx.AsyncClient(timeout=10)
    try:
        response = await client.options(model.base_url, headers=_custom_headers(model))
        return openai_compatible.ProbeResult(
            model_id=model.id,
            reachable=response.status_code < 500,
            authentication=response.status_code not in {401, 403},
            error=None if response.status_code < 500 else f"HTTP {response.status_code}",
        )
    except (httpx.HTTPError, ValueError) as exc:
        return openai_compatible.ProbeResult(model_id=model.id, reachable=False, error=str(exc))
    finally:
        if own_client:
            await client.aclose()


async def _litellm_complete(
    model: ModelConfig,
    prompt: str,
    system: str | None,
    parameters: dict[str, Any] | None,
) -> dict[str, Any]:
    try:
        import litellm
    except ImportError as exc:
        raise RuntimeError("install modelgauntlet[litellm] to use this adapter") from exc
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    response = await litellm.acompletion(
        model=resolve_env_reference(model.model, required=False) or model.model,
        messages=messages,
        api_base=model.base_url,
        api_key=resolve_model_secret(model),
        **(parameters or {}),
    )
    return response.model_dump() if hasattr(response, "model_dump") else dict(response)

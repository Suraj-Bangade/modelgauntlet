"""Reproducibility metadata for historical comparisons."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from typing import Any

from modelgauntlet import __version__
from modelgauntlet.config.models import ModelConfig, resolve_env_reference

_SECRET_KEYS = {"api_key", "apikey", "access_token", "authorization", "password", "secret"}


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: ("<redacted>" if key.casefold() in _SECRET_KEYS else _redact(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def runtime_environment(concurrency: int) -> dict[str, Any]:
    return {
        "modelgauntlet_version": __version__,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.system(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "byteorder": sys.byteorder,
        "concurrency": concurrency,
    }


def fingerprint(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def model_snapshot(model: ModelConfig) -> dict[str, Any]:
    """Capture configuration without resolving or storing any secret value."""
    return {
        "id": model.id,
        "protocol": model.protocol,
        "model": resolve_env_reference(model.model, required=False) or model.model,
        "base_url": model.base_url,
        "capabilities": model.capabilities.model_dump(),
        "deployment": model.deployment.model_dump() if model.deployment else None,
        "default_parameters": _redact(model.default_parameters),
        "harness_models": model.harness_models,
        "pricing": model.pricing.model_dump() if model.pricing else None,
    }


def deployment_fingerprints(snapshots: list[dict[str, Any]]) -> dict[str, str]:
    """Fingerprint endpoint, engine, hardware, and model-serving configuration."""
    return {snapshot["id"]: fingerprint(snapshot) for snapshot in snapshots}

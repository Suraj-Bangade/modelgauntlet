"""Dispatch external benchmark selections to maintained harness adapters."""

from __future__ import annotations

from .base import ADAPTER_PROTOCOL_VERSION, BenchmarkAdapter
from .harbor import HarborAdapter
from .inspect import InspectAdapter

_ADAPTERS: dict[str, BenchmarkAdapter] = {
    "inspect": InspectAdapter(),
    "harbor": HarborAdapter(),
}


def get_adapter(name: str) -> BenchmarkAdapter:
    try:
        adapter = _ADAPTERS[name]
    except KeyError as exc:
        raise ValueError(f"unsupported benchmark adapter: {name}") from exc
    if adapter.protocol_version != ADAPTER_PROTOCOL_VERSION:
        raise RuntimeError(
            f"adapter protocol mismatch for {name}: expected "
            f"{ADAPTER_PROTOCOL_VERSION}, found {adapter.protocol_version}"
        )
    return adapter

"""Protocol shared by maintained external benchmark adapters."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from modelgauntlet.benchmarks.catalog import CatalogEntry
from modelgauntlet.config.models import ModelConfig
from modelgauntlet.config.suites import BenchmarkSelection, SuiteConfig
from modelgauntlet.normalization import ResultRecord

ADAPTER_PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class AdapterContext:
    run_path: Path
    model: ModelConfig
    suite: SuiteConfig
    selection: BenchmarkSelection
    catalog: CatalogEntry


@dataclass(frozen=True)
class AdapterRun:
    protocol_version: int
    adapter_name: str
    adapter_version: str
    records: tuple[ResultRecord, ...]
    expected_records: int | None
    artifacts: tuple[str, ...] = ()


class BenchmarkAdapter(Protocol):
    name: str
    protocol_version: int

    def execute(self, context: AdapterContext) -> AdapterRun:
        """Execute the official harness and return item-level normalized records."""


def normalized_item_id(context: AdapterContext, raw_id: str) -> str:
    if context.catalog.public_item_ids:
        return raw_id
    return hashlib.sha256(f"{context.catalog.id}:{raw_id}".encode()).hexdigest()[:20]

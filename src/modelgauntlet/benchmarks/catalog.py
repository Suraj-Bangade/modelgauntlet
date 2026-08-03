"""Versioned metadata for maintained external benchmark harnesses."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from modelgauntlet.resources import packaged_path


class CatalogEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    release: str
    adapter: Literal["inspect", "harbor"]
    task: str
    harness: str
    harness_version: str
    source_url: str | None = None
    license: str = "proprietary"
    profile: Literal["capability", "agent_system", "deployment"]
    description: str
    visibility: Literal["public", "private"] = "public"
    public_item_ids: bool = True
    executable_env: str | None = None
    requires_privileged_containers: bool = False
    aggregation: Literal["item_mean", "category_macro"] = "item_mean"
    primary_metric: str = "__only__"
    metric_min: float = 0
    metric_max: float = 1
    metric_reducer: Literal["scalar", "mean_components"] = "scalar"
    release_parameter: str | None = None

    @model_validator(mode="after")
    def valid_metric_range(self) -> CatalogEntry:
        if self.metric_max <= self.metric_min:
            raise ValueError("metric_max must be greater than metric_min")
        return self


class BenchmarkCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    benchmarks: list[CatalogEntry]

    def by_id(self, benchmark_id: str) -> CatalogEntry:
        matches = [entry for entry in self.benchmarks if entry.id == benchmark_id]
        if not matches:
            raise KeyError(f"benchmark is not registered: {benchmark_id}")
        if len(matches) > 1:
            raise KeyError(f"benchmark has multiple releases; use resolve(): {benchmark_id}")
        return matches[0]

    def resolve(self, benchmark_id: str, release: str) -> CatalogEntry:
        matches = [
            entry
            for entry in self.benchmarks
            if entry.id == benchmark_id and entry.release == release
        ]
        if not matches:
            raise KeyError(f"benchmark release is not registered: {benchmark_id}@{release}")
        return matches[0]


def load_catalog(extra_paths: list[str] | None = None) -> BenchmarkCatalog:
    checkout = Path("benchmarks/catalog.yaml")
    paths = [checkout if checkout.exists() else packaged_path("benchmarks", "catalog.yaml")]
    private_paths = [
        path
        for path in os.environ.get("MODELGAUNTLET_PRIVATE_CATALOGS", "").split(os.pathsep)
        if path
    ]
    paths.extend(Path(path).expanduser() for path in [*(extra_paths or []), *private_paths])
    entries = []
    for path in paths:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        entries.extend(payload.get("benchmarks", []))
    catalog = BenchmarkCatalog(benchmarks=entries)
    releases = [(entry.id, entry.release) for entry in catalog.benchmarks]
    if len(releases) != len(set(releases)):
        raise ValueError("benchmark catalog ID/release pairs must be unique")
    return catalog

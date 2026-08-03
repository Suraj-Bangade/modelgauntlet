"""Run directory and JSONL persistence."""

from __future__ import annotations

import json
import secrets
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from modelgauntlet.normalization import ResultRecord


def new_run_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{secrets.token_hex(4)}"


def create_run_directory(results_dir: str | Path, run_id: str | None = None) -> Path:
    root = Path(results_dir)
    selected_id = run_id or new_run_id()
    path = root / selected_id
    path.mkdir(parents=True, exist_ok=run_id is not None)
    (path / "raw-artifacts").mkdir(exist_ok=True)
    return path


def append_result(path: str | Path, record: ResultRecord) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")


def read_results(path: str | Path) -> list[ResultRecord]:
    target = Path(path)
    if not target.exists():
        return []
    with target.open(encoding="utf-8") as handle:
        return [ResultRecord.model_validate(json.loads(line)) for line in handle if line.strip()]


def materialize_run(run_path: str | Path) -> tuple[Path, Path] | None:
    """Create queryable DuckDB metadata and a nested Parquet result table."""
    path = Path(run_path)
    results = path / "results.jsonl"
    if not results.exists() or results.stat().st_size == 0:
        return None
    database = path / "run.duckdb"
    parquet = path / "results.parquet"
    connection = duckdb.connect(str(database))
    try:
        connection.execute(
            "CREATE OR REPLACE TABLE results AS "
            "SELECT * FROM read_json_auto(?, format='newline_delimited')",
            [str(results.resolve())],
        )
        escaped_parquet = str(parquet.resolve()).replace("'", "''")
        connection.execute(f"COPY results TO '{escaped_parquet}' (FORMAT PARQUET)")
        manifest = path / "run.json"
        if manifest.exists():
            payload = manifest.read_text(encoding="utf-8")
            connection.execute(
                "CREATE OR REPLACE TABLE run_metadata AS SELECT ? AS manifest_json",
                [payload],
            )
    finally:
        connection.close()
    return database, parquet

"""NVIDIA telemetry with raw DCGM collection and nvidia-smi snapshots."""

from __future__ import annotations

import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

FIELDS = ("timestamp", "index", "utilization_gpu", "memory_used_mib", "power_w", "temperature_c")


class DcgmCollector:
    """Manage a raw `dcgmi dmon` process scoped to one benchmark run."""

    def __init__(self, output_path: str | Path, interval_ms: int = 1000) -> None:
        if interval_ms < 100:
            raise ValueError("DCGM interval must be at least 100 ms")
        self.output_path = Path(output_path)
        self.interval_ms = interval_ms
        self.process: subprocess.Popen[str] | None = None
        self._handle: IO[str] | None = None

    def start(self) -> None:
        executable = shutil.which("dcgmi")
        if executable is None:
            raise RuntimeError("dcgmi is not installed")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.output_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            [executable, "dmon", "-d", str(self.interval_ms)],
            stdout=self._handle,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def stop(self) -> None:
        if self.process is None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
        if self._handle is not None:
            self._handle.close()
        self.process = None
        self._handle = None


def sample() -> list[dict[str, str]]:
    """Return one best-effort GPU sample; unavailable telemetry is never zero."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return []
    query = "index,utilization.gpu,memory.used,power.draw,temperature.gpu"
    result = subprocess.run(
        [executable, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    timestamp = datetime.now(UTC).isoformat()
    rows = []
    for line in result.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) == 5:
            rows.append(dict(zip(FIELDS, [timestamp, *values], strict=True)))
    return rows

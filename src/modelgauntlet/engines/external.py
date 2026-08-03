"""Adapters for optional external benchmark engines."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EngineStatus:
    name: str
    installed: bool
    executable: str | None


def status() -> list[EngineStatus]:
    return [
        EngineStatus("promptfoo", shutil.which("promptfoo") is not None, shutil.which("promptfoo")),
        EngineStatus("inspect", shutil.which("inspect") is not None, shutil.which("inspect")),
        EngineStatus("harbor", shutil.which("harbor") is not None, shutil.which("harbor")),
        EngineStatus("guidellm", shutil.which("guidellm") is not None, shutil.which("guidellm")),
        EngineStatus("dcgmi", shutil.which("dcgmi") is not None, shutil.which("dcgmi")),
    ]


def run_engine(
    name: str,
    args: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    executable = shutil.which(name)
    if executable is None:
        raise RuntimeError(f"{name} is not installed; install the optional engine to use this command")
    process_env = os.environ.copy()
    process_env.update(env or {})
    return subprocess.run(
        [executable, *args],
        cwd=cwd,
        env=process_env,
        text=True,
        capture_output=True,
        check=False,
    )

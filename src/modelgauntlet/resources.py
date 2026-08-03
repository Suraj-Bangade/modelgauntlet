"""Locate data files in a source checkout or installed wheel."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path


def packaged_path(*parts: str) -> Path:
    return Path(str(files("modelgauntlet").joinpath("resources", *parts)))

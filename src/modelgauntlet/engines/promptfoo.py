"""Promptfoo integration boundary."""

from pathlib import Path

from .external import run_engine


def evaluate(config: str | Path, *, output: str | Path | None = None):
    args = ["eval", "-c", str(config)]
    if output:
        args.extend(["--output", str(output)])
    return run_engine("promptfoo", args)

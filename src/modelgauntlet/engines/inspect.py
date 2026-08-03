"""Inspect AI integration boundary."""

from .external import run_engine


def evaluate(task: str, *args: str):
    return run_engine("inspect", ["eval", task, *args])

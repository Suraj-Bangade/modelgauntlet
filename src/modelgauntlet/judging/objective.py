"""Deterministic response grading without executing model-generated code."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from modelgauntlet.benchmarks.packs import Assertion


@dataclass(frozen=True)
class ObjectiveGrade:
    score: float | None
    details: list[dict[str, Any]]


def _json_value(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE)
    return json.loads(stripped)


def _resolve_path(value: Any, path: str) -> Any:
    current = value
    for component in path.split("."):
        if isinstance(current, list):
            current = current[int(component)]
        else:
            current = current[component]
    return current


def _tool_calls(response: dict[str, Any] | None) -> list[dict[str, Any]]:
    if response is None:
        return []
    calls = []
    try:
        openai_calls = response["choices"][0]["message"].get("tool_calls", [])
    except (KeyError, IndexError, TypeError):
        openai_calls = []
    for call in openai_calls:
        function = call.get("function", {})
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                pass
        calls.append({"name": function.get("name"), "arguments": arguments})
    for block in response.get("content", []):
        if isinstance(block, dict) and block.get("type") == "tool_use":
            calls.append({"name": block.get("name"), "arguments": block.get("input", {})})
    return calls


def _evaluate(
    text: str,
    assertion: Assertion,
    response: dict[str, Any] | None,
) -> tuple[bool, str | None]:
    expected = assertion.value
    actual_text = text if assertion.case_sensitive else text.casefold()
    expected_text = str(expected) if assertion.case_sensitive else str(expected).casefold()
    try:
        if assertion.type == "exact":
            return actual_text.strip() == expected_text.strip(), None
        if assertion.type == "contains":
            return expected_text in actual_text, None
        if assertion.type == "regex":
            flags = 0 if assertion.case_sensitive else re.IGNORECASE
            return re.search(str(expected), text, flags) is not None, None
        if assertion.type == "json_valid":
            _json_value(text)
            return True, None
        if assertion.type == "json_equals":
            return _json_value(text) == expected, None
        if assertion.type == "json_path_equals":
            if not assertion.path:
                return False, "json_path_equals requires path"
            return _resolve_path(_json_value(text), assertion.path) == expected, None
        if assertion.type == "numeric":
            match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", text)
            if not match:
                return False, "no numeric value found"
            return abs(float(match.group()) - float(expected)) <= assertion.tolerance, None
        if assertion.type == "tool_called":
            return any(call["name"] == expected for call in _tool_calls(response)), None
        if assertion.type == "tool_arguments_equals":
            if not isinstance(expected, dict) or "name" not in expected:
                return False, "tool_arguments_equals requires name and arguments"
            return any(
                call["name"] == expected["name"]
                and call["arguments"] == expected.get("arguments", {})
                for call in _tool_calls(response)
            ), None
    except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError) as exc:
        return False, str(exc)
    return False, f"unsupported assertion type: {assertion.type}"


def grade_objective(
    text: str,
    assertions: list[Assertion],
    response: dict[str, Any] | None = None,
) -> ObjectiveGrade:
    if not assertions:
        return ObjectiveGrade(score=None, details=[])
    earned = 0.0
    available = sum(assertion.weight for assertion in assertions)
    details = []
    for assertion in assertions:
        passed, error = _evaluate(text, assertion, response)
        if passed:
            earned += assertion.weight
        details.append(
            {
                "type": assertion.type,
                "passed": passed,
                "weight": assertion.weight,
                "error": error,
            }
        )
    return ObjectiveGrade(score=earned / available, details=details)

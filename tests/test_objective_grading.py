import pytest

from modelgauntlet.benchmarks.packs import Assertion
from modelgauntlet.judging.objective import grade_objective


@pytest.mark.parametrize(
    ("text", "assertion"),
    [
        ("Answer", Assertion(type="exact", value="answer", case_sensitive=False)),
        ("prefix NEEDLE suffix", Assertion(type="contains", value="NEEDLE")),
        ("item-482", Assertion(type="regex", value=r"item-\d{3}")),
        ('{"valid": true}', Assertion(type="json_valid")),
        ('```json\n{"x": [1, 2]}\n```', Assertion(type="json_equals", value={"x": [1, 2]})),
        (
            '{"users": [{"role": "admin"}]}',
            Assertion(type="json_path_equals", path="users.0.role", value="admin"),
        ),
        ("The answer is 3.1415.", Assertion(type="numeric", value=3.14, tolerance=0.002)),
    ],
)
def test_supported_assertions_pass(text, assertion):
    grade = grade_objective(text, [assertion])
    assert grade.score == 1
    assert grade.details[0]["passed"] is True


def test_weighted_assertions_and_parse_failures():
    grade = grade_objective(
        "alpha",
        [
            Assertion(type="contains", value="alpha", weight=3),
            Assertion(type="json_valid", weight=1),
        ],
    )
    assert grade.score == pytest.approx(0.75)
    assert grade.details[1]["error"]


def test_no_assertions_is_ungraded():
    grade = grade_objective("anything", [])
    assert grade.score is None
    assert grade.details == []


def test_openai_and_anthropic_tool_calls_are_graded():
    assertion = Assertion(
        type="tool_arguments_equals",
        value={"name": "weather", "arguments": {"city": "Paris", "country": "US"}},
    )
    openai_response = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "weather",
                                "arguments": '{"city":"Paris","country":"US"}',
                            }
                        }
                    ]
                }
            }
        ]
    }
    anthropic_response = {
        "content": [
            {
                "type": "tool_use",
                "name": "weather",
                "input": {"city": "Paris", "country": "US"},
            }
        ]
    }
    assert grade_objective("", [assertion], openai_response).score == 1
    assert grade_objective("", [assertion], anthropic_response).score == 1

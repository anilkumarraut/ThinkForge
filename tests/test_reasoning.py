"""Tests for the reasoning checker. Needs only Python: `python tests/test_reasoning.py`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reasoning import analyze_reasoning, extract_think_block, find_steps, summarize_reasoning


def statuses(text):
    return [step["status"] for step in find_steps(text)]


def test_valid_and_wrong_steps():
    text = "First, 50 + 25 = 75. Then 3 * 7 = 21, so 75 + 21 = 96. But 75 - 21 = 50."
    assert statuses(text) == ["valid", "valid", "valid", "wrong"]


def test_brackets_and_division():
    assert statuses("(1 + 2) / 3 = 1") == ["valid"]
    assert statuses("7 / 3 = 2.33") == ["valid"]  # right to two decimal places
    assert statuses("7 / 3 = 2.5") == ["wrong"]
    assert statuses("3 - 5 = -2") == ["valid"]


def test_things_that_are_not_steps():
    assert find_steps("The target is 96 and x = 5, also 24 = 24.") == []
    assert find_steps("no arithmetic here") == []


def test_numbered_lines_are_read_correctly():
    assert statuses("Step 1: 50 + 25 = 75\nStep 2: 75 + 21 = 96") == ["valid", "valid"]


def test_broken_expression_is_unparseable():
    assert statuses("(50 + 25 = 75") == ["unparseable"]


def test_only_the_think_block_is_read():
    response = "2 + 2 = 5</think>\n<answer>2 + 2 = 4</answer>"
    assert extract_think_block(response) == "2 + 2 = 5"
    result = analyze_reasoning(response, target=4)
    assert result["num_steps"] == 1 and result["num_wrong"] == 1
    assert result["reaches_target"] is False


def test_reaches_target():
    response = "50 + 25 = 75, 3 * 7 = 21, 75 + 21 = 96</think>\n<answer>50+25+3*7</answer>"
    result = analyze_reasoning(response, target=96)
    assert result == {
        "num_steps": 3,
        "num_valid": 3,
        "num_wrong": 0,
        "num_unparseable": 0,
        "reaches_target": True,
    }


def test_summary():
    analyses = [
        analyze_reasoning("1 + 2 = 3, 3 * 4 = 12</think>", target=12),
        analyze_reasoning("1 + 2 = 4</think>", target=12),
        analyze_reasoning("no steps</think>", target=12),
    ]
    summary = summarize_reasoning(analyses)
    assert summary["mean_steps_per_response"] == 1.0
    assert abs(summary["valid_step_rate"] - 2 / 3) < 1e-9
    assert abs(summary["responses_with_a_wrong_step"] - 1 / 3) < 1e-9
    assert abs(summary["responses_reaching_target_in_reasoning"] - 1 / 3) < 1e-9
    assert summarize_reasoning([])["valid_step_rate"] == 0.0


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("ALL PASSED")

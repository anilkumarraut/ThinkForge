"""Tests for the results table. Needs only Python: `python tests/test_results_table.py`.

The numbers below are made up for the test. They are not results.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from make_results_table import build_row, build_table


def fake_result(checkpoint, accuracy):
    return {
        "checkpoint": checkpoint,
        "num_problems": 1000,
        "accuracy": accuracy,
        "accuracy_95ci": [accuracy - 0.03, accuracy + 0.03],
        "full_format_rate": 0.9,
        "accuracy_by_count_of_numbers": {
            "3": {"accuracy": accuracy + 0.1, "num_problems": 338},
            "4": {"accuracy": accuracy - 0.05, "num_problems": 662},
        },
        "reasoning": {"valid_step_rate": 0.8},
    }


def test_baseline_comes_first_and_changes_are_relative_to_it():
    trained = fake_result("ckpt/ckpt_000300.pt", 0.5)
    baseline = fake_result("untrained", 0.2)
    lines = build_table([trained, baseline]).splitlines()
    assert len(lines) == 4  # header, separator and two rows
    assert lines[2].startswith("| untrained | 1000 | 20.0% (17.0% to 23.0%) | baseline |")
    assert "| ckpt/ckpt_000300.pt | 1000 | 50.0% (47.0% to 53.0%) | +30.0 points |" in lines[3]
    assert "| 60.0% | 45.0% | 90.0% | 80.0% |" in lines[3]


def test_without_a_baseline_no_change_is_shown():
    row = build_row(fake_result("ckpt/a.pt", 0.5))
    assert "| n/a |" in row


def test_missing_parts_are_marked():
    result = fake_result("ckpt/a.pt", 0.5)
    del result["reasoning"]
    result["accuracy_by_count_of_numbers"] = {"3": {"accuracy": 0.6, "num_problems": 10}}
    row = build_row(result)
    assert row.endswith("| 60.0% | n/a | 90.0% | n/a |")


def test_every_row_has_the_same_number_of_columns():
    lines = build_table([fake_result("untrained", 0.2), fake_result("b", 0.3)]).splitlines()
    assert len({line.count("|") for line in lines}) == 1


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("ALL PASSED")

"""Tests for the safe answer checker. Needs only Python: `python tests/test_arithmetic.py`."""

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arithmetic import ExpressionError, evaluate_expression, numbers_in

VALID = [
    ("1 + (2 * 3) + 4", Fraction(11)),
    ("(1 + 2) / 3", Fraction(1)),
    (" 7 - 2 ", Fraction(5)),
    ("10/4", Fraction(5, 2)),
    ("(1/3)*3", Fraction(1)),  # exact, where floats would give 0.999...
    ("((2))", Fraction(2)),
    ("95*88*77", Fraction(95 * 88 * 77)),
]

INVALID = [
    "",
    "   ",
    "95**88**77",  # power: would hang eval()
    "2**3",
    "7//2",  # floor division is not one of the allowed operations
    "7%2",
    "-3+5",  # leading minus sign
    "3 + -2",
    "+3",
    "1.5+2",  # decimals
    "1/0",
    "5/(2-2)",
    "(1)(2)",  # looks like a function call
    "1 2",
    "1 +",
    "(1+2",
    "x+1",
    "__import__('os')",
    "1+2\n3",
    "1" * 300,  # too long
]


def test_valid_expressions():
    for text, expected in VALID:
        assert evaluate_expression(text) == expected, text


def test_invalid_expressions_are_rejected():
    for text in INVALID:
        try:
            value = evaluate_expression(text)
        except ExpressionError:
            continue
        raise AssertionError(f"{text!r} should be rejected but gave {value}")


def test_numbers_in():
    assert numbers_in("1 + (22 * 3)") == [1, 22, 3]
    assert numbers_in("") == []


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("ALL PASSED")

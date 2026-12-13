"""Checking the model's written reasoning (new in ThinkForge).

The reward only looks at the final answer. This module looks at the working
inside <think>...</think>: it finds every step of the form

    50 + 25 = 75

and checks the arithmetic exactly. That makes it possible to ask whether a
model that gets the right answer also reasons correctly on the way there, and
how that changes during training.
"""

import re
from fractions import Fraction

from arithmetic import ExpressionError, evaluate_expression

# An expression, an equals sign, then a number. The expression must start with
# a digit or an opening bracket.
_STEP = re.compile(r"((?:\(|\d)[\d+\-*/() ]*?)\s*=\s*(-?\d+(?:\.\d+)?)")
_OPERATOR = re.compile(r"[+\-*/]")
_THINK = re.compile(r"^(.*?)</think>", re.DOTALL)


def extract_think_block(response: str) -> str:
    """The text before </think>. The prompt already ends with "<think>", so
    the model's response starts inside the block."""
    match = _THINK.search(response)
    return match.group(1) if match else response


def _matches(value: Fraction, written: str) -> bool:
    """Does the computed value equal the number the model wrote?

    A decimal such as 2.33 is accepted for 7/3: it only has to be right to
    the number of decimal places written.
    """
    if "." not in written:
        return value == Fraction(written)
    decimals = len(written.split(".")[1])
    return abs(value - Fraction(written)) <= Fraction(1, 10**decimals)


def find_steps(text: str) -> list:
    """Every "expression = number" step in the text, each marked as
    "valid", "wrong" (the arithmetic is incorrect) or "unparseable"."""
    steps = []
    for expression, written in _STEP.findall(text):
        expression = expression.strip()
        if not _OPERATOR.search(expression):
            continue  # something like "24 = 24" is not a calculation
        try:
            value = evaluate_expression(expression)
        except ExpressionError:
            status = "unparseable"
        else:
            status = "valid" if _matches(value, written) else "wrong"
        steps.append({"expression": expression, "written": written, "status": status})
    return steps


def analyze_reasoning(response: str, target: int) -> dict:
    """Summarise the arithmetic in one response's reasoning."""
    steps = find_steps(extract_think_block(response))
    num_valid = sum(step["status"] == "valid" for step in steps)
    num_wrong = sum(step["status"] == "wrong" for step in steps)
    reaches_target = any(
        step["status"] == "valid" and _matches(Fraction(int(target)), step["written"])
        for step in steps
    )
    return {
        "num_steps": len(steps),
        "num_valid": num_valid,
        "num_wrong": num_wrong,
        "num_unparseable": len(steps) - num_valid - num_wrong,
        # A correct calculation in the reasoning that equals the target.
        "reaches_target": reaches_target,
    }


def summarize_reasoning(analyses: list) -> dict:
    """Combine the analyses of many responses into overall rates."""
    total_steps = sum(a["num_steps"] for a in analyses)
    count = max(len(analyses), 1)
    return {
        "mean_steps_per_response": total_steps / count,
        "valid_step_rate": sum(a["num_valid"] for a in analyses) / max(total_steps, 1),
        "wrong_step_rate": sum(a["num_wrong"] for a in analyses) / max(total_steps, 1),
        "responses_with_a_wrong_step": sum(a["num_wrong"] > 0 for a in analyses) / count,
        "responses_reaching_target_in_reasoning": sum(a["reaches_target"] for a in analyses) / count,
    }

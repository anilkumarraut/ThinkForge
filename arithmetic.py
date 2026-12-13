"""Safe evaluation of arithmetic expressions written by the model.

New in ThinkForge. Calling Python's eval() on the model's text would run
whatever the model wrote. This module parses the text instead and computes the
result itself, so nothing the model writes is ever executed. Only whole numbers,
+, -, *, / and parentheses are accepted, and the arithmetic is exact
(fractions, not floats).
"""

import ast
import operator
import re
from fractions import Fraction

# An answer for 4 numbers is about 30 characters, so this is generous.
MAX_EXPRESSION_LENGTH = 200

_ALLOWED_CHARS = re.compile(r"[0-9+\-*/() ]+")

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


class ExpressionError(ValueError):
    """The text is not a valid arithmetic expression under the rules above."""


def evaluate_expression(text: str) -> Fraction:
    """Return the exact value of an expression such as "(1 + 2) / 3".

    Raises ExpressionError for anything else: other operators (**, //, %),
    a leading minus sign, decimals, names, division by zero or overlong text.
    """
    text = text.strip()
    if not text:
        raise ExpressionError("empty expression")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise ExpressionError("expression too long")
    if not _ALLOWED_CHARS.fullmatch(text):
        raise ExpressionError("character not allowed")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        raise ExpressionError("not a valid expression") from error
    return _evaluate_node(tree.body)


def _evaluate_node(node: ast.AST) -> Fraction:
    # A whole number. bool is excluded because True/False are ints in Python.
    if isinstance(node, ast.Constant):
        if type(node.value) is not int:
            raise ExpressionError("only whole numbers are allowed")
        return Fraction(node.value)

    # left <operator> right
    if isinstance(node, ast.BinOp):
        apply = _BINARY_OPERATORS.get(type(node.op))
        if apply is None:
            raise ExpressionError("operator not allowed")
        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ExpressionError("division by zero")
        return apply(left, right)

    # Everything else, such as -3 or (1)(2), is rejected.
    raise ExpressionError("expression form not allowed")


def numbers_in(text: str) -> list:
    """All whole numbers that appear in the text, in order."""
    return [int(n) for n in re.findall(r"\d+", text)]

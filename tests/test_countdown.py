"""Tests for the reward function and the train/test split.

Needs torch and pandas: `python tests/test_countdown.py`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from countdown_task import (
    ResumableSampler,
    answer_reward_function,
    problem_key,
    reward_function,
    split_dataset,
)

END = "<|im_end|>"


def response(expression: str) -> str:
    # The prompt already ends with "<think>", so the model's text starts after it.
    return f"some reasoning</think>\n<answer>{expression}</answer>{END}"


def test_answer_reward():
    cases = [
        ("1 + (2 * 3) + 4", [1, 2, 3, 4], 11, 1.0),
        (" (1 + 2) / 3 ", [1, 2, 3], 1, 1.0),
        ("1 + 2 + 3", [1, 2, 3], 7, 0.0),  # wrong value
        ("1 + 2", [1, 2, 3], 3, 0.0),  # a number is unused
        ("1 + 1 + 2", [1, 2], 4, 0.0),  # a number is used twice
        ("95**88**77", [95, 88, 77], 5, 0.0),
        ("2**3", [2, 3], 8, 0.0),
        ("7//2", [7, 2], 3, 0.0),
        ("-3+5", [3, 5], 2, 0.0),
    ]
    for expression, numbers, target, expected in cases:
        got = answer_reward_function(response(expression), numbers, target)
        assert got == expected, (expression, got)


def test_answer_reward_accepts_numpy_inputs():
    # The dataset gives numbers as a numpy array and the target as numpy int.
    numbers = np.array([1, 2, 3, 4])
    assert answer_reward_function(response("1+2*3+4"), numbers, np.int64(11)) == 1.0


def test_no_answer_block():
    assert answer_reward_function("just text", [1, 2], 3) == 0.0


def test_total_reward():
    result = reward_function(response("1+2"), [1, 2], 3, END)
    assert result["reward_info"] == {"format_reward": 1.0, "answer_reward": 1.0}
    assert abs(result["reward"] - 1.1) < 1e-9


def make_data(num_rows: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(num_rows):
        nums = rng.integers(1, 30, size=rng.integers(3, 5))
        rows.append({"nums": nums, "target": int(rng.integers(10, 100))})
    # Add copies of some problems with the numbers in a different order.
    for row in rows[:200]:
        rows.append({"nums": row["nums"][::-1].copy(), "target": row["target"]})
    return pd.DataFrame(rows)


def test_hashed_split_has_no_overlap():
    data = make_data()
    train, test = split_dataset(data, test_size=100, method="hashed")
    train_keys = set(train["nums"].map(problem_key))
    test_keys = list(test["nums"].map(problem_key))
    assert len(test) == 100
    assert len(set(test_keys)) == 100, "one test problem per set of numbers"
    assert not train_keys & set(test_keys), "a test problem shares numbers with training"
    assert len(train) + 100 <= len(data)


def test_hashed_split_is_stable():
    data = make_data()
    _, test_a = split_dataset(data, test_size=100, method="hashed")
    # Shuffling the rows must not change which problems are in the test set.
    shuffled = data.sample(frac=1.0, random_state=1).reset_index(drop=True)
    _, test_b = split_dataset(shuffled, test_size=100, method="hashed")
    assert list(test_a["nums"].map(problem_key)) == list(test_b["nums"].map(problem_key))


def test_positional_split_matches_upstream():
    data = make_data()
    train, test = split_dataset(data, test_size=128, method="positional")
    assert len(test) == 128 and len(train) == len(data) - 128
    assert test.index[-1] == data.index[-1]


def test_resumable_sampler():
    full = list(ResumableSampler(50, seed=3))
    assert sorted(full) == list(range(50))
    assert full != list(range(50)), "order should be shuffled"
    assert list(ResumableSampler(50, seed=3, start_index=20)) == full[20:]
    assert list(ResumableSampler(50, seed=4)) != full


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("ALL PASSED")

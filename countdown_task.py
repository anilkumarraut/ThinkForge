# Modified from GRPO-Zero (https://github.com/policy-gradient/GRPO-Zero), Apache-2.0.
# Changes: answers are checked with a safe parser instead of eval(); the test
# set is chosen by hashing so no test problem also appears in training; a
# sampler whose shuffle order can be resumed.
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from arithmetic import ExpressionError, evaluate_expression, numbers_in
from data_types import MiniBatch
from tokenizer import Tokenizer

SYSTEM_MESSAGE = (
    "You are a helpful assistant. You first think about the reasoning process "
    "in your mind and then provide the user with the answer."
)
USER_TEMPLATE = (
    "Using the numbers {numbers}, create an equation that equals {target}. "
    "You can use basic arithmetic operations (+, -, *, /) and each number can only be used once. "
    "Show your work in <think> </think> tags. "
    "And return the final answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>."
)
RESPONSE_PROMPT = "Let me solve this step by step.\n<think>"


def problem_key(nums) -> str:
    """Two problems with the same numbers in any order get the same key."""
    return " ".join(str(n) for n in sorted(int(n) for n in nums))


def split_dataset(data: pd.DataFrame, test_size: int, method: str = "hashed"):
    """Split the dataset into (train, test).

    "positional" is the original split: the last `test_size` rows are the test
    set. Some of those rows use the same numbers as training rows.

    "hashed" (new in ThinkForge) picks `test_size` sets of numbers by hashing
    them, keeps one test problem per set, and removes every problem that uses
    one of those sets from training. The choice depends only on the numbers,
    so it is the same on every machine and every run.
    """
    if method == "positional":
        return data.iloc[:-test_size], data.iloc[-test_size:]
    if method != "hashed":
        raise ValueError(f"unknown split method: {method}")

    keys = data["nums"].map(problem_key)
    hashes = {key: hashlib.sha256(key.encode()).hexdigest() for key in keys.unique()}
    test_keys = sorted(hashes, key=hashes.get)[:test_size]
    is_test = keys.isin(set(test_keys))

    train = data[~is_test]
    # One problem per chosen set of numbers, in hash order.
    test = data[is_test].assign(_key=keys[is_test]).drop_duplicates("_key")
    test = test.set_index("_key").loc[test_keys].reset_index(drop=True)
    return train, test


class CountdownTasksDataset(Dataset):
    """Prepare Countdown Tasks for training"""

    def __init__(
        self,
        tokenizer: Tokenizer,
        data_path: str,
        split: str = "train",
        test_size: int = 100,
        split_method: str = "hashed",
        max_examples: Optional[int] = None,
    ):
        data = pd.read_parquet(Path(data_path) / "data")
        train, test = split_dataset(data, test_size, split_method)
        self.data = train if split == "train" else test
        if max_examples is not None:
            self.data = self.data.iloc[:max_examples]
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.iloc[idx].to_dict()
        item.update(self.encode_prefix(item["nums"], item["target"]))
        return item

    def encode_prefix(self, numbers: List[int], target: int):
        """Prefix is the *actual* input to the model."""
        user_message = USER_TEMPLATE.format(numbers=numbers, target=target)
        prefix = self.tokenizer.encode_chat_with_response_prompt(
            [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": user_message},
            ],
            RESPONSE_PROMPT,
        )
        tokens = self.tokenizer.tokenize(prefix)
        return {
            "prefix": prefix,
            "prefix_tokens": tokens.tokens,
            "prefix_token_ids": tokens.ids,
        }

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]]) -> MiniBatch:
        """Collate examples into a batch."""
        numbers = [item["nums"] for item in batch]
        target = [item["target"] for item in batch]
        prefix = [item["prefix"] for item in batch]
        prefix_tokens = [item["prefix_tokens"] for item in batch]
        prefix_token_ids = [item["prefix_token_ids"] for item in batch]
        return MiniBatch(
            numbers=numbers,
            target=target,
            prefix=prefix,
            prefix_tokens=prefix_tokens,
            prefix_token_ids=prefix_token_ids,
        )


class ResumableSampler(Sampler):
    """Shuffled order of the training questions that a resumed run can rejoin.

    The order is decided only by the seed, so it can be rebuilt at any time.
    A resumed run passes `start_index` (questions already used) to continue
    from the right place instead of starting the shuffle again.
    """

    def __init__(self, num_examples: int, seed: int, start_index: int = 0):
        self.num_examples = num_examples
        self.seed = seed
        self.start_index = start_index

    def __iter__(self):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed)
        order = torch.randperm(self.num_examples, generator=generator, device="cpu")
        return iter(order[self.start_index :].tolist())

    def __len__(self):
        return max(self.num_examples - self.start_index, 0)


def format_reward_function(response: str, end_token: Optional[str] = None) -> float:
    """
    Checks if the response follows the format <think>...</think><answer>...</answer>
    """
    # Strip end token if present
    if end_token and response.endswith(end_token):
        response = response[: -len(end_token)]

    think_regex = r"<think>.*?<\/think>"
    answer_regex = r"<answer>.*?<\/answer>"
    full_format_regex = r"^<think>.*?<\/think>\n<answer>.*?<\/answer>$"

    think_match = re.search(think_regex, response, re.DOTALL)
    answer_match = re.search(answer_regex, response, re.DOTALL)
    full_format_match = re.match(full_format_regex, response, re.DOTALL)

    if full_format_match:
        return 1.0

    reward = 0.0

    if think_match:
        reward += 0.1

    if answer_match:
        reward += 0.5

    return reward


def answer_reward_function(
    response: str, numbers: List[int] = None, target: int = None
) -> float:
    """
    Checks if the answer uses all numbers exactly once and evaluates to the target
    """
    answer_regex = r"<answer>(.*?)<\/answer>"
    answer_match = re.search(answer_regex, response, re.DOTALL)
    if not answer_match:
        return 0.0

    answer_content = answer_match.group(1)

    # Work out the value without executing the model's text.
    try:
        result = evaluate_expression(answer_content)
    except ExpressionError:
        return 0.0

    # Check if the answer uses all numbers exactly once
    if sorted(numbers_in(answer_content)) != sorted(int(n) for n in numbers):
        return 0.0

    # Check if the answer evaluates to the target (exact arithmetic)
    return 1.0 if result == int(target) else 0.0


def reward_function(
    response: str,
    numbers: List[int] = None,
    target: int = None,
    end_token: str = None,
) -> Dict[str, Any]:
    """Reward function for Countdown Tasks.

    Total reward = 0.1 * format_reward + answer_reward
    """
    format_reward = format_reward_function("<think>" + response, end_token)
    answer_reward = answer_reward_function(response, numbers, target)
    return {
        "reward": format_reward * 0.1 + answer_reward,
        "reward_info": {
            "format_reward": format_reward,
            "answer_reward": answer_reward,
        },
    }

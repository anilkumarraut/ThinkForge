"""Measuring accuracy on held-out problems (new in ThinkForge).

Evaluation is greedy (the same answer every time), runs on problems that never
appear in training, and reports how sure the number is.
"""

import math
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from countdown_task import CountdownTasksDataset, reward_function
from reasoning import analyze_reasoning, summarize_reasoning
from thinkForge import rollout


def wilson_interval(successes: int, total: int, z: float = 1.96):
    """95% confidence interval for an accuracy measured on `total` problems.

    With few problems the true accuracy could be several points away from the
    measured one. This gives the range it is likely to lie in.
    """
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


@torch.no_grad()
def evaluate(model, tokenizer, device, dtype, config, max_examples=None, greedy=True):
    """Run the model on the test set and return a dictionary of results."""
    test_dataset = CountdownTasksDataset(
        data_path=config["data"]["path"],
        tokenizer=tokenizer,
        split="test",
        test_size=config["data"]["test_size"],
        split_method=config["data"].get("split_method", "hashed"),
        max_examples=max_examples,
    )
    # The DataLoader gets its own generator so it never touches the random
    # numbers that training uses.
    dataloader = DataLoader(
        test_dataset,
        shuffle=False,
        collate_fn=CountdownTasksDataset.collate_fn,
        generator=torch.Generator(device=device),
        # Half the training batch, because answers may be twice as long.
        batch_size=max(config["training"]["batch_size"] // 2, 1),
        drop_last=False,
    )

    correct = 0
    full_format = 0
    finished = 0
    total = 0
    by_size = defaultdict(lambda: [0, 0])  # how many numbers -> [correct, total]
    reasoning = []  # one analysis of the written working per answer

    for batch in dataloader:
        episodes = rollout(
            model=model,
            tokenizer=tokenizer,
            batch=batch,
            max_gen_len=config["training"]["max_gen_len"] * 2,
            num_answer_per_question=1,
            reward_function=reward_function,
            device=device,
            dtype=dtype,
            greedy=greedy,
        )
        for numbers, target, episode in zip(batch.numbers, batch.target, episodes):
            response = episode.text[len(episode.prefix) :]
            reasoning.append(analyze_reasoning(response, target))
            is_correct = episode.reward_info["answer_reward"] == 1.0
            total += 1
            correct += is_correct
            full_format += episode.reward_info["format_reward"] == 1.0
            finished += episode.is_finished
            by_size[len(numbers)][0] += is_correct
            by_size[len(numbers)][1] += 1

    low, high = wilson_interval(correct, total)
    return {
        "accuracy": correct / max(total, 1),
        "accuracy_95ci": [low, high],
        "num_problems": total,
        "num_correct": correct,
        "full_format_rate": full_format / max(total, 1),
        "finished_rate": finished / max(total, 1),
        "accuracy_by_count_of_numbers": {
            str(size): {"accuracy": c / n, "num_problems": n}
            for size, (c, n) in sorted(by_size.items())
        },
        # How sound the arithmetic inside <think> is (see reasoning.py).
        "reasoning": summarize_reasoning(reasoning),
        "decoding": "greedy" if greedy else "sampled",
    }

# ThinkForge report

> **Draft. No experiments have been run yet.** The method sections below describe the code as it is. Every section marked *To fill in* is empty on purpose and must be completed only from runs of this repository. Do not add a number that did not come from a result file.

## 1. Summary

*To fill in after the first runs: one paragraph with the question, the main number and what it means.*

## 2. Question

Does reinforcement learning with GRPO teach `Qwen2.5-3B-Instruct` to solve Countdown puzzles it could not solve before, when measured on problems it has never seen, and how much does that cost on a single rented GPU?

Follow-up questions, in the order they will be tackled:

1. Does dividing the advantage by the group's standard deviation help on this task?
2. Do LoRA adapters match full fine-tuning?
3. As accuracy rises, does the arithmetic in the model's written working become more correct?

## 3. Setup

| | |
|---|---|
| Model | `Qwen2.5-3B-Instruct` |
| Method | GRPO: 32 questions and 8 answers per question in each step, one update per step, token-level loss, no KL term |
| Optimizer | AdamW, learning rate `1e-5`, gradient clipping at 1.0 |
| Task | Countdown, 3 or 4 numbers ([dataset](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)) |
| Reward | 1.0 for a correct answer, plus up to 0.1 for the output format |
| Hardware | *To fill in: GPU model, memory, provider and price per hour* |
| Software | PyTorch 2.6, this repository at commit *to fill in* |

## 4. How results are measured

**Test set.** 1,000 problems chosen by hashing each problem's sorted numbers. Every training problem that uses one of those sets of numbers is removed from training, so no test problem shares its numbers with a training problem. In the dataset's original split, 48 of the 128 test problems did.

**Decoding.** Greedy: the most likely token at every step, up to 2,048 generated tokens. A model therefore always gets the same score.

**What counts as correct.** The text inside `<answer>` must use every given number exactly once, contain only whole numbers, `+`, `-`, `*`, `/` and parentheses, and equal the target exactly. The value is computed with fractions, and the text is never executed.

**Uncertainty.** Each accuracy is reported with a 95% Wilson confidence interval. On 1,000 problems that interval is about 3 points either side near 50% accuracy, so differences smaller than that are not claimed.

**Reasoning.** Every step of the form `a + b = c` inside `<think>` is checked. The share of correct steps is reported next to accuracy.

**Seeds.** *To fill in: how many seeds were run for each setting. With three seeds, a difference can be described but not called statistically significant.*

## 5. Results

### 5.1 Baseline and first trained model

*To fill in. Create the table with:*

```bash
uv run evaluate.py --output results/baseline.json
uv run evaluate.py --ckpt ckpt/ckpt_000300.pt --output results/step300.json
uv run python make_results_table.py results/*.json --output results/table.md
```

*Paste `results/table.md` here.*

### 5.2 Learning curve

*To fill in: accuracy at each saved checkpoint, as a table or a plot.*

### 5.3 Standard deviation normalization

*To fill in.*

### 5.4 LoRA compared with full fine-tuning

*To fill in: accuracy, peak GPU memory, seconds per step and checkpoint size for each.*

### 5.5 Reasoning during training

*To fill in: the share of valid reasoning steps at each checkpoint.*

## 6. Cost

*To fill in for every run: GPU hours, price per hour and total cost.*

| Run | Steps | GPU hours | Cost |
|---|---|---|---|
| | | | |

## 7. Limitations

These are known before any run and should stay in the final report:

- **One task and one model.** Countdown is a testbed. Nothing here shows the findings carry over to other tasks or models.
- **Not comparable with other Countdown numbers.** The test set, decoding and answer checking here differ from other projects that use this dataset, so their reported accuracies cannot be set beside these.
- **Few seeds.** The budget allows about three seeds per setting.
- **Full fine-tuning precision.** With full fine-tuning the weights are stored in `bfloat16`, and small updates may be rounded away. LoRA adapters are stored in `float32`. A difference between the two could partly come from that. *To fill in once the precision check has been run.*
- **The reasoning check is narrow.** It only verifies steps written as `a + b = c`. Reasoning written in words is not checked.
- **Resume is exact on a tiny test model.** *To fill in: whether an interrupted run on the GPU matched an uninterrupted one.*

*To fill in: anything that went wrong or surprised you during the runs. Negative results belong here too.*

## 8. How to reproduce

```bash
bash scripts/aws_setup.sh
bash scripts/aws_run.sh
uv run evaluate.py --output results/baseline.json
uv run evaluate.py --ckpt ckpt/ckpt_000300.pt --output results/step300.json
```

*To fill in: the exact config file and seed for every run reported above.*

## 9. Credits

ThinkForge builds on [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero). See the Acknowledgements in [README.md](README.md) for the full list.

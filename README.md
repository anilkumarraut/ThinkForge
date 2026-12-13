# ThinkForge

ThinkForge trains a language model to reason by trial and feedback. The model attempts a problem several times, a program scores each attempt, and the model is nudged toward the attempts that scored best. It never sees a worked example.

The project is built around one idea: **a result is only worth reporting if it can be checked.** So the test problems are kept strictly apart from the training problems, a stopped run can be continued exactly, the model's answers are never executed as code, and the code has tests that run on a laptop.

> ThinkForge builds on the open-source [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero) trainer (Apache-2.0), which provides the model, tokenizer and core training loop. Everything listed under [What is in this repository](#what-is-in-this-repository) as new or modified was done here.

## Where things stand

No training run has been made on a GPU yet, so there are no results to report. The code below is written and passes its tests on a CPU with a tiny stand-in model.

| Phase | Goal | Code | Run on a GPU | Results |
|---|---|---|---|---|
| 1 | A trainer whose results can be trusted | Written and tested | No | None |
| 2 | Measure what the training really buys | Not started | No | None |
| 3 | Make it faster and cheaper | One of three items | No | None |
| 4 | Look inside the model | First tool only | No | None |
| 5 | Write it up and share it | Table script and report draft | n/a | None |

The full plan is in the [Roadmap](#roadmap-the-1000-hour-plan). The report draft is in [REPORT.md](REPORT.md).

## How it works

### The training loop

ThinkForge fine-tunes `Qwen2.5-3B-Instruct` with GRPO (Group Relative Policy Optimization), a reinforcement learning method introduced by DeepSeek. One training step looks like this:

1. **Ask.** Take 32 questions.
2. **Try.** Have the model write 8 answers to each one. They differ because every token is drawn at random from the model's predictions.
3. **Score.** Give every answer a reward.
4. **Learn.** Within each question's group of 8, make the above-average answers more likely and the below-average ones less likely.

Step 4 is what gives the method its name. An answer with reward $r$, in a group with mean reward $\mu$ and standard deviation $\sigma$, gets the advantage

$$A = \frac{r - \mu}{\sigma + 10^{-4}}$$

and the model is updated to raise the log-probability of each token it wrote in that answer, in proportion to $A$:

$$\text{loss} = -\frac{1}{T}\sum_{\text{tokens } t} A \cdot \log \pi_\theta(t)$$

Here $T$ is the number of tokens generated in the whole batch. Because the group's own average is the yardstick, no second network is needed to predict how good an answer should be.

Three choices keep the method simple and light on memory:

- There is one update per batch of answers.
- Every token carries equal weight in the loss, and there is no KL penalty, following [DAPO](https://arxiv.org/abs/2503.14476). Without the KL term, no second copy of the model has to be held in memory.
- Answers that run out of room before finishing can be left out of the update (`skip_unfinished_episodes`).

The division by $\sigma$ can be switched off (`advantage_std_normalization: false`) so the two variants can be compared.

### The task

Training uses [Countdown](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4) puzzles. The model gets three or four numbers and a target, and has to combine all of the numbers with `+`, `-`, `*` and `/` to hit the target:

```
Numbers: 3, 7, 25, 50     Target: 96
Answer:  50 + 25 + (3 * 7)
```

Countdown is a testbed. It was chosen because a program can check an answer instantly and exactly, and can also check each step of the working. The trainer itself would work on any task where a program can judge the answer.

### The reward

The model is asked to show its working and then answer:

```
<think>step-by-step working</think>
<answer>the final expression</answer>
```

| Part | Reward |
|---|---|
| **Answer** | `1.0` if the expression uses every given number exactly once and equals the target, otherwise `0` |
| **Format** | `0.1` for exactly the layout above. Failing that, `0.01` for a complete `<think>` block plus `0.05` for a complete `<answer>` block |

The two parts are added, so the best possible reward is `1.1`.

## What is in this repository

**Training**

| File | Status | What it does |
|---|---|---|
| `train.py` | Modified | The training loop. Added: a step limit, `--resume`, a data order that can be resumed, optional LoRA, S3 backup and the Spot check |
| `thinkForge.py` | Modified | Generates answers and updates the model. Added: greedy decoding, the switch for $\sigma$, and dropping finished answers from the batch while generating |
| `qwen2_model.py` | Modified | The Qwen2 model. Added: one method that shrinks the KV cache to the answers still running |
| `optimizer.py` | Modified | AdamW that can keep its state in ordinary memory. Added: loading that keeps the state there, in `float32`, when a run resumes |
| `lora.py` | New | LoRA adapters written by hand |
| `runtime.py` | New | Loads the config and model for both training and evaluation |
| `tokenizer.py`, `data_types.py` | Unchanged | Tokenizer wrapper and data containers |

**Task and scoring**

| File | Status | What it does |
|---|---|---|
| `countdown_task.py` | Modified | Prompts, dataset and rewards. Added: the leak-free test split, safe answer checking and the resumable sampler |
| `arithmetic.py` | New | Works out the value of an answer by parsing it, with exact fractions. The answer is never run as code |
| `reasoning.py` | New | Finds every `a + b = c` step in the model's working and checks the arithmetic |

**Measuring and reporting**

| File | Status | What it does |
|---|---|---|
| `evaluation.py`, `evaluate.py` | New | Scores a model on the held-out test set |
| `make_results_table.py` | New | Turns saved evaluation results into a Markdown table |
| `REPORT.md` | New | Report draft. The method is written; the results sections are empty until runs exist |

**Reliability and cloud**

| File | Status | What it does |
|---|---|---|
| `checkpoint.py` | New | Saves and restores everything a run needs to continue: weights, optimizer state, step and random state |
| `cloud.py` | New | Copies checkpoints to S3 and checks for an AWS Spot interruption warning |
| `scripts/aws_setup.sh`, `scripts/aws_run.sh` | New | Prepare an AWS GPU instance, and train on it with automatic resume |
| `tests/` | New | Six test files that need no GPU |

### What differs when you read a score

Three of the changes alter what an accuracy number means, so scores from ThinkForge cannot be set beside scores from the base trainer or from other projects using this dataset:

- **Test set.** The test set is 1,000 problems chosen by hashing each problem's sorted numbers, and every training problem that uses one of those sets of numbers is removed. In the dataset's original split (the last 128 rows), 48 test problems share their numbers with a training problem. `split_method: "positional"` restores the original split.
- **Decoding.** Evaluation always takes the most likely token, so the same model always gets the same score. The original evaluation sampled at random.
- **Checking.** The answer's value must equal the target exactly, and a leading minus sign is not accepted.

## Using it

You need a Linux machine with an NVIDIA GPU. The default config needs 48GB of GPU memory. `config_24GB.yaml` fits in 24GB by keeping the optimizer's state in ordinary memory, which takes about 25GB of RAM.

### Set up

```bash
pip install uv
uv sync

sudo apt update; sudo apt install git-lfs -y; git lfs install
git clone https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4
git clone https://huggingface.co/Qwen/Qwen2.5-3B-Instruct
```

### Train

```bash
uv run train.py                             # 48GB GPU
uv run train.py --config config_24GB.yaml   # 24GB GPU
```

Training runs for `max_steps` steps (500 by default) and saves the weights to `ckpt/` every 100 steps and at the end. To check your setup first, set `max_steps: 2`.

### Continue a stopped run

```bash
uv run train.py --resume
```

The full training state is saved to `ckpt/resume_latest.pt` every `resume_save_interval` steps (50 by default), so at most that many steps are repeated. For full fine-tuning this file is about three times the size of a weights file, because it also holds the optimizer's state.

### Measure

```bash
# the untrained model, as the baseline
uv run evaluate.py --output results/baseline.json

# a trained checkpoint
uv run evaluate.py --ckpt ckpt/ckpt_000300.pt --output results/step300.json

# one table from all saved results
uv run python make_results_table.py results/*.json --output results/table.md
```

Each result holds the accuracy with a 95% confidence interval, the accuracy on 3-number and 4-number problems separately, how often the output format is exact, and what share of the arithmetic steps in the model's working are correct. The table puts the untrained model first and shows every other model's change from it.

During training, a quicker evaluation on the first `eval_size` test problems (128 by default) runs every `eval_interval` steps.

### Train with LoRA

Set `lora.enabled: true`. The model's weights are then frozen, and small adapters beside each linear layer are trained in their place. At rank 16 that is about 30 million trainable numbers, against about 3 billion, and a checkpoint of about 120MB, against about 6GB. Raise `learning_rate` when you turn it on (`1.0e-4` is a common starting point), and give `evaluate.py` the same config when you score a LoRA checkpoint.

### Run the tests

None of the tests need a GPU, the dataset or the pretrained model.

```bash
uv run python tests/test_arithmetic.py      # the answer checker
uv run python tests/test_countdown.py       # rewards and the train/test split
uv run python tests/test_training.py        # exact resume, LoRA and generation, on a tiny model
uv run python tests/test_reasoning.py       # the checker for the model's working
uv run python tests/test_cloud.py           # the Spot check, against a stand-in for AWS
uv run python tests/test_results_table.py   # the results table
```

### Main settings

| Setting | Default | Meaning |
|---|---|---|
| `training.max_steps` | 500 | Stop after this many steps |
| `training.learning_rate` | `1.0e-5` | Raise it when LoRA is on |
| `training.advantage_std_normalization` | true | Divide the advantage by $\sigma$ |
| `training.resume_save_interval` | 50 | Steps between saves of the resume state |
| `training.ckpt_save_interval` | 100 | Steps between saves of the weights |
| `training.eval_interval`, `training.eval_size` | 10, 128 | The quick evaluation during training |
| `training.memory_efficient_adamw` | false | Keep the optimizer's state in ordinary memory (the 24GB mode) |
| `data.test_size`, `data.split_method` | 1000, `hashed` | The held-out test set |
| `lora.enabled`, `lora.rank`, `lora.alpha` | false, 16, 32 | LoRA adapters |
| `cloud.s3_uri` | empty | Where to back up checkpoints |
| `cloud.watch_spot_interruption` | false | Save and stop on an AWS Spot warning |

## Running on AWS

| Instance | GPU memory | RAM | Config |
|---|---|---|---|
| `g6e.xlarge` | 48GB | 32GB | `config.yaml` |
| `g6.4xlarge` | 24GB | 64GB | `config_24GB.yaml` |

24GB instances with only 16GB of RAM, such as `g5.xlarge` and `g6.xlarge`, cannot hold the optimizer's state.

1. In Service Quotas, ask for an increase to "Running On-Demand G and VT instances". A new account starts at 0 vCPUs. `g6e.xlarge` needs 4 and `g6.4xlarge` needs 16.
2. Launch an instance with the Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) and a 150GB disk.
3. Copy this folder to the instance, connect over SSH, and run:

```bash
bash scripts/aws_setup.sh                  # installs everything, downloads the data and model, runs the tests
tmux                                       # keeps training going if you disconnect
bash scripts/aws_run.sh                    # 48GB GPU
bash scripts/aws_run.sh config_24GB.yaml   # 24GB GPU
```

`aws_run.sh` always resumes, so running it again carries on with the same run. If training crashes it restarts, up to five times.

4. Download your results, then terminate the instance so billing stops.

**Keeping checkpoints.** An instance's disk is deleted when the instance is terminated. Set `cloud.s3_uri` (for example `s3://my-bucket/run1`) and every checkpoint is copied to S3 as it is saved. The instance needs permission to write to the bucket. On a fresh instance, `--resume` fetches the resume file from S3 when it is not on the disk.

**Spot instances.** Set `cloud.watch_spot_interruption: true`. After each step, training asks AWS whether the two-minute interruption warning has been issued. If it has, training saves its state and stops. One step can take longer than two minutes, and a full resume file is large, so the regular saves are the real safeguard. With LoRA the resume file is small and saves quickly.

## Roadmap: the 1,000-hour plan

This is the work plan. The hours are estimates and will be revised. A box is ticked only when the item is finished and, where it applies, has been run on a GPU with the real model. "Code done" means written and passing its CPU tests.

The plan favors coding time and careful measurement over GPU spending (about $100 to $150 in total). It relies on one property of Countdown: a small program can check every step of every answer exactly, so questions about the model's reasoning can be settled without a paid judge.

| Phase | Goal | Estimated hours | Status |
|---|---|---|---|
| 1 | Foundation: a trainer whose results can be trusted | 150 | Code done, no GPU run yet |
| 2 | Measure what RL really buys | 130 | Not started |
| 3 | Make it faster and cheaper | 220 | Started |
| 4 | Look inside the model | 285 | Started |
| 5 | Write it up and share it | 175 | Started |
| | Reserve and long shots | 40 | |

### Phase 1: Foundation (about 150 hours)

- [ ] **Exact checkpoint resume**: save and restore the weights, optimizer state, step and random state, with a test that an interrupted run continues identically. *Code done; CPU test passes; not yet verified on a GPU.*
- [x] **Safer answer checker**: replace Python `eval` with a parser-based arithmetic checker, with unit tests.
- [ ] **Evaluation harness**: 1,000 de-duplicated held-out problems, greedy decoding, and accuracy broken down by problem size. *Code done; split verified on the real dataset; not yet run with the model.*
- [ ] **Baseline and first results**: accuracy of the untrained `Qwen2.5-3B-Instruct` compared with the trained model, with GPU hours and cost.
- [ ] **LoRA adapters written by hand**, compared with full fine-tuning on accuracy, memory, speed and checkpoint size. *Adapter code done; comparison not run.*
- [ ] **Interruptible training**: periodic checkpoints to cloud storage and automatic resume, so runs can use cheap interruptible GPUs. *Code done (S3 backup, Spot warning check, restart script); the warning check is tested against a stand-in for AWS; not yet run on AWS.*
- [ ] **Multi-seed ablation**: whether dividing the advantage by the group standard deviation helps on this task, across 3 seeds. *Config switch done; experiment not run.*

### Phase 2: Measure what RL really buys (about 130 hours)

- [ ] **Precision check**: count how many weights actually change per optimizer step when training in `bfloat16`, compared with `float32` LoRA adapters.
- [ ] **RL versus sampling**: compare the trained model with the untrained model that simply samples N answers and keeps one the checker accepts, at the same number of generated tokens.
- [ ] **Does it transfer?** Test the trained model on 5 and 6 numbers, other number ranges and Game of 24, against a control model that was only taught the output format.

### Phase 3: Make it faster and cheaper (about 220 hours)

- [ ] **Faster answer generation**: drop finished answers from the batch, share the prompt cache within a group and compile the decode step, with tokens per second measured before and after each change. *Dropping finished answers: code done, and a CPU test shows the output is identical; the speedup is not yet measured. The other two are not started.*
- [ ] **Run on a free 16GB GPU**: hand-written 8-bit and 4-bit weights with LoRA on a smaller Qwen2.5 model, with accuracy compared against the 48GB setup.
- [ ] **Qwen3 support**, verified by matching the reference model's outputs.

### Phase 4: Look inside the model (about 285 hours)

- [ ] **Is the reasoning real?** Track, across checkpoints and seeds, how often the steps in `<think>` are valid arithmetic and whether the final answer depends on them. *The step checker is done and reported by `evaluate.py`; there are no checkpoints to run it on yet, and the test of whether the answer depends on the steps is not started.*
- [ ] **What did training change?** Compare the model's weights and activations before and after training: which layers moved, and how much of the gain a single steering vector recovers.

### Phase 5: Write it up and share it (about 175 hours)

- [ ] **Short write-ups** as each phase finishes, with seeds, costs and negative results stated plainly.
- [ ] **A full report** in the style of a reproducibility paper. *[REPORT.md](REPORT.md) has the question, setup, measurement method and known limitations; every results section is empty until runs exist.*
- [ ] **Pull requests upstream** where the changes fit.

### Long shots (if hours remain)

- [ ] **Smarter training**: stop an answer early once its remaining numbers cannot reach the target, and pick questions by exact difficulty.
- [ ] **Self-play**: let the model propose its own puzzles, with the checker grading them. Published attempts report that this often collapses, so a clear negative result is a likely outcome.

## Acknowledgements

ThinkForge is a modified version of [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero) by the policy-gradient authors, used under the Apache License 2.0. The license is in [LICENSE](LICENSE), and every modified file is marked at the top.

It also rests on:

- [DeepSeekMath](https://arxiv.org/abs/2402.03300), which introduced the GRPO algorithm.
- [DAPO](https://arxiv.org/abs/2503.14476), for the token-level loss and other refinements to GRPO.
- [TinyZero](https://github.com/Jiayi-Pan/TinyZero), for the Countdown dataset and an earlier GRPO implementation.
- [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment/tree/main), for a clear implementation and tutorial.
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), the pretrained model.
- [LoRA](https://arxiv.org/abs/2106.09685), the adapter method implemented in `lora.py`.

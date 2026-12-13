# ThinkForge

ThinkForge fine-tunes a pretrained language model to reason using reinforcement learning, with minimal dependencies and low GPU memory usage. It depends only on `tokenizers` for tokenization and `pytorch` for training.

> **ThinkForge is based on [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)** (Apache-2.0, commit `d41bb48`). The model, optimizer, tokenizer and core training code come from that project. This repository extends it; see [What ThinkForge changes](#what-thinkforge-changes) for exactly which parts are different and the [Roadmap](#roadmap-the-1000-hour-plan) for the planned 1,000 hours of work.

- No `transformers` and `vLLM` dependencies!
- The default config is set to run on a single A40 GPU (48GB VRAM) for a few hours to get good results. (An A40 costs `$0.44` per hour if you rent it from RunPod.)
- We also support training with a 24GB VRAM GPU (e.g., an RTX 4090 GPU) by offloading the optimizer to CPU. Fortunately, this only adds a small overhead to the training because we only update the policy network a few hundred times during the entire training process.
- ThinkForge supports several training improvements from the [DAPO project](https://arxiv.org/abs/2503.14476), including:
  - **Token-level policy gradient loss**: every token is equally weighted in the policy gradient loss.
  - **Removing KL Divergence**: the KL divergence is not used in the policy gradient loss. This reduces GPU memory usage as we no longer need the reference policy network.
  - **Overlong episode filtering**: skips unfinished episodes that exceed context length limits. This stabilizes training. Though we disabled it by default to observe model learning under limited context length. Set `skip_unfinished_episodes` to `true` to enable it.

## What ThinkForge changes

| File | Status | Change |
|---|---|---|
| `qwen2_model.py`, `optimizer.py`, `tokenizer.py`, `data_types.py` | Unchanged from GRPO-Zero | |
| `thinkForge.py` | Renamed from `grpo.py` | One docstring reworded |
| `train.py` | Modified | Optional `max_steps` limit with a final checkpoint |
| `countdown_task.py` | Modified | Answers containing `**` or `//` are rejected before evaluation, so an expression such as `95**88**77` cannot stall training |
| `config.yaml`, `config_24GB.yaml` | Modified | `max_steps` setting |
| `README.md` | Modified | AWS EC2 instructions, this section and the roadmap |

No training results are reported yet. Numbers will be added here only from runs of this repository.

## Roadmap: the 1,000-hour plan

**Status: planned. Hours logged so far: 0 of about 1,000.**

This is the work plan for ThinkForge. Nothing below is done yet. A box is ticked only when the item is finished and tested, and results are added only from runs of this repository. The hours are estimates and will be revised as the work goes on.

The plan is built to need coding time and careful measurement more than GPU money (about $100 to $150 in total). It leans on one property of the Countdown task: a small program can check every step of every answer exactly, so questions about the model's reasoning can be answered without a paid judge.

| Phase | Goal | Estimated hours | Status |
|---|---|---|---|
| 1 | Foundation: a trainer whose results can be trusted | 150 | Not started |
| 2 | Measure what RL really buys | 130 | Not started |
| 3 | Make it faster and cheaper | 220 | Not started |
| 4 | Look inside the model | 285 | Not started |
| 5 | Write it up and share it | 175 | Not started |
| | Reserve and long shots | 40 | |

### Phase 1: Foundation (about 150 hours)

- [ ] **Exact checkpoint resume**: save and restore the weights, optimizer state, step and random state, with a test that an interrupted run continues identically.
- [ ] **Safer answer checker**: replace Python `eval` with a parser-based arithmetic checker, with unit tests.
- [ ] **Evaluation harness**: at least 1,000 de-duplicated held-out problems, fixed decoding, and accuracy broken down by problem size.
- [ ] **Baseline and first results**: accuracy of the untrained `Qwen2.5-3B-Instruct` compared with the trained model, with GPU hours and cost.
- [ ] **LoRA adapters written by hand**, compared with full fine-tuning on accuracy, memory, speed and checkpoint size.
- [ ] **Interruptible training**: periodic checkpoints to cloud storage and automatic resume, so runs can use cheap interruptible GPUs.
- [ ] **Multi-seed ablation**: whether dividing the advantage by the group standard deviation helps on this task, across 3 seeds.

### Phase 2: Measure what RL really buys (about 130 hours)

- [ ] **Precision check**: count how many weights actually change per optimizer step when training in `bfloat16`, compared with `float32` LoRA adapters.
- [ ] **RL versus sampling**: compare the trained model with the untrained model that simply samples N answers and keeps one the checker accepts, at the same number of generated tokens.
- [ ] **Does it transfer?** Test the trained model on 5 and 6 numbers, other number ranges and Game of 24, against a control model that was only taught the output format.

### Phase 3: Make it faster and cheaper (about 220 hours)

- [ ] **Faster answer generation**: drop finished answers from the batch, share the prompt cache within a group and compile the decode step, with tokens per second measured before and after each change.
- [ ] **Run on a free 16GB GPU**: hand-written 8-bit and 4-bit weights with LoRA on a smaller Qwen2.5 model, with accuracy compared against the 48GB setup.
- [ ] **Qwen3 support**, verified by matching the reference model's outputs.

### Phase 4: Look inside the model (about 285 hours)

- [ ] **Is the reasoning real?** Track, across checkpoints and seeds, how often the steps in `<think>` are valid arithmetic and whether the final answer depends on them.
- [ ] **What did training change?** Compare the model's weights and activations before and after training: which layers moved, and how much of the gain a single steering vector recovers.

### Phase 5: Write it up and share it (about 175 hours)

- [ ] **Short write-ups** as each phase finishes, with seeds, costs and negative results stated plainly.
- [ ] **A full report** in the style of a reproducibility paper.
- [ ] **Pull requests back to GRPO-Zero** where the changes fit.

### Long shots (if hours remain)

- [ ] **Smarter training**: stop an answer early once its remaining numbers cannot reach the target, and pick questions by exact difficulty.
- [ ] **Self-play**: let the model propose its own puzzles, with the checker grading them. Published attempts report that this often collapses, so a clear negative result is a likely outcome.

## Algorithm

Group Relative Policy Optimization (GRPO) is an algorithm proposed by Deepseek for training large language models with reinforcement learning. The idea is simple: for each question, we randomly sample multiple answers. The advantage of an answer is then defined as the normalized reward. This gets rid of the value estimation network. In particular, we implement the following algorithm:

1. For each training step, randomly sample $N$ questions $q_1, q_2, \cdots, q_N$.
2. For each question $q_i$, sample $M$ answers $a_{i,1}, a_{i,2}, \cdots, a_{i,M}$.
3. Compute the reward $r_{i,j}$ for each answer $a_{i,j}$.
4. Compute the mean and std of the rewards for each question $q_i$.

$$
\begin{aligned}
\mu_i &\leftarrow \text{mean}(r_{i,1}, r_{i,2}, \cdots, r_{i,M}) \\
\sigma_i &\leftarrow \text{std}(r_{i,1}, r_{i,2}, \cdots, r_{i,M})
\end{aligned}
$$

5. For each token $t$ in the answer $a_{i,j}$, compute the advantage as

$$A_{i,j}[t] \leftarrow \frac{r_{i,j} - \mu_i}{\sigma_i}$$

6. Compute policy gradient using PPO surrogate objective. For simplicity, we will only do one policy update per iteration, in which the gradient of the PPO objective is equivalent to following vanilla policy gradient estimation (per token).

$$
\nabla_\theta \log \pi_\theta(a_{i,j}[t]) \cdot A_{i,j}[t]
$$

7. Update the policy network $\pi(\theta)$ using the gradient. Go back to step 1.

## CountDown Task

We are going to train the Qwen2.5 models on the [CountDown task](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4). Given a list of 3 or 4 numbers and a target number, the model needs to generate a mathematical expression using simple arithmetic operations (+, -, \*, /) that evaluates to the target number. For example:

```
Question: Given 1 2 3 4 and a target number 11. Show an expression that evaluates to 11.
Answer: 1 + (2 * 3) + 4
```

## Reward Function

To solve the CountDown task, we will use ThinkForge to train the model to generate the chain of thought reasoning before generating the final expression. Specifically, the model is trained to follow the format:

```
<think>Model step by step reasoning</think>
<answer>Final answer</answer>
```

The reward is the sum of two components:

1. **Format Reward**: The model earns `0.1` when it follows the specified format exactly. Otherwise it earns partial credit: `0.01` for a complete `<think>` block, plus `0.05` for a complete `<answer>` block.
2. **Answer Reward**: The model receives a reward of `1` if its final answer uses each provided number exactly once and correctly evaluates to the target value, otherwise it receives `0`.

## Training

We use the `Qwen2.5-3B-Instruct` model for training. To train the model, run the following commands:

```bash
# initialize the environment
pip install uv
uv sync

# install git-lfs
apt update; apt install git-lfs -y; git lfs install

# download the dataset
git clone https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4

# download the pretrained model
git clone https://huggingface.co/Qwen/Qwen2.5-3B-Instruct
# train the model
uv run train.py
# train the model with a 24GB VRAM GPU (e.g., an RTX 4090 GPU)
uv run train.py --config config_24GB.yaml
```

Training stops after `max_steps` steps (500 by default) and saves a final checkpoint to `ckpt/`. Change `max_steps` in the config file, or remove it to train on the whole dataset. Set it to `2` for a quick test of your setup.

### Running on AWS EC2

The code runs on EC2 without changes. Choose an instance:

| Instance | GPU memory | RAM | Config |
|---|---|---|---|
| `g6e.xlarge` | 48GB | 32GB | `config.yaml` |
| `g6.4xlarge` | 24GB | 64GB | `config_24GB.yaml` |

`config_24GB.yaml` keeps about 25GB of optimizer state in system RAM, so 24GB GPU instances with only 16GB of RAM (such as `g5.xlarge` and `g6.xlarge`) will not work.

1. In Service Quotas, request an increase for "Running On-Demand G and VT instances". The default is 0 vCPUs; `g6e.xlarge` needs 4 and `g6.4xlarge` needs 16.
2. Launch an On-Demand instance with the Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) and a 150GB disk. Avoid Spot instances, because an interrupted run cannot be resumed.
3. Copy this folder to the instance, connect over SSH, and run the following inside the folder:

```bash
# keep training alive if the connection drops
tmux

# initialize the environment
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv sync

# install git-lfs
sudo apt update; sudo apt install git-lfs -y; git lfs install

# download the dataset and the pretrained model
git clone https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4
git clone https://huggingface.co/Qwen/Qwen2.5-3B-Instruct

# train the model (add --config config_24GB.yaml on a 24GB GPU)
uv run train.py
```

4. Download your checkpoint from `ckpt/`, then terminate the instance to stop billing.

## Acknowledgements

ThinkForge is a modified version of [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero) by the policy-gradient authors, used under the Apache License 2.0. The license is included in [LICENSE](LICENSE), and modified files are marked at the top.

GRPO-Zero in turn builds on:

- [DeepSeekMath](https://arxiv.org/abs/2402.03300) for the GRPO algorithm.
- [DAPO](https://arxiv.org/abs/2503.14476) for its enhancements to the original GRPO algorithm.
- [TinyZero](https://github.com/Jiayi-Pan/TinyZero) for its implementation of GRPO and the [CountDown-Tasks-3to4](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4) dataset.
- [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment/tree/main) for its clear implementation and tutorial on the GRPO algorithm.
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) for the pretrained model used in this project.

# Existing minimal / from-scratch GRPO and RL-for-LLM-reasoning repos (state as of 2026-12-13)

Method note: repo pages, raw source files and the GitHub REST API were fetched on 2026-12-13. Code-level statements (what `train.py` / `grpo.py` do) come from a fetch-and-summarise pass over the raw files, not from running the code; anyone relying on a specific line should re-open the file. Items marked UNVERIFIED were not confirmed against a primary source.

## 1. What does each minimal/educational GRPO repo implement?

### Takeaway
The niche is crowded at the "single training script that shows an aha moment" level, but every repo stops there: GRPO-Zero (Qwen2.5-3B-Instruct, Countdown, PyTorch-only, no KL, single update) has been frozen since 18 Apr 2025 with 16 commits and no published accuracy number in its README. The only repos with stronger engineering (nano-aha-moment: resume, 500-example eval, KL, VinePPO switch) pay for it with vLLM + DeepSpeed + transformers and an 80 GB GPU.

### Cited Findings

**GRPO-Zero (policy-gradient/GRPO-Zero)**
- 1,927 stars, 101 forks, Apache-2.0, created 2025-04-08, last push 2025-04-18, not archived; 16 commits on main — [GitHub API](https://api.github.com/repos/policy-gradient/GRPO-Zero), [repo page](https://github.com/policy-gradient/GRPO-Zero)
- Files: `config.yaml`, `config_24GB.yaml`, `countdown_task.py`, `data_types.py`, `grpo.py`, `optimizer.py`, `qwen2_model.py`, `tokenizer.py`, `train.py`, `pyproject.toml`, `uv.lock`. No tests directory, no eval script, no inference script — [repo page](https://github.com/policy-gradient/GRPO-Zero)
- Dependencies: README says it "only depend[s] on `tokenizers` for tokenization and `pytorch` for training"; no transformers, no vLLM — [repo page](https://github.com/policy-gradient/GRPO-Zero)
- Model/task: Qwen2.5-3B-Instruct on Countdown using the `Jiayi-Pan/Countdown-Tasks-3to4` dataset — [repo page](https://github.com/policy-gradient/GRPO-Zero)
- Hardware/cost claim: default config targets one A40 (48 GB), "a few hours", A40 quoted at $0.44/h on RunPod; `config_24GB.yaml` offloads optimizer state to CPU for an RTX 4090-class card — [repo page](https://github.com/policy-gradient/GRPO-Zero)
- Algorithm: DAPO-style token-level loss, KL term removed (no reference model), optional overlong-episode filtering (`skip_unfinished_episodes`, off by default), one policy update per rollout batch so the PPO surrogate reduces to per-token policy gradient — [repo page](https://github.com/policy-gradient/GRPO-Zero)
- Loss as coded: `obj = log_probs * batch_advantages[:, None]`, normalised by batch-wide generated-token count; no old log-probs, no ratio, no clip, no KL; entropy is computed and logged only; `clip_grad_norm_` once after all micro-batches — [grpo.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/grpo.py)
- Advantage: per-question group, `(reward - mean) / (std + 1e-4)` with numpy population std — [grpo.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/grpo.py)
- Rollout: plain multinomial sampling at temperature 1.0 (no temperature/top-p/top-k parameter), KV cache, under `torch.autocast` with configured dtype — [grpo.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/grpo.py)
- Default config: batch 256 = 32 questions x 8 answers, `max_gen_len` 1024, `micro_batch_size` 2, lr 1e-5, `max_grad_norm` 1.0, seed 1337, `test_size` 128, eval every 10 steps, checkpoint every 100 steps, dtype bfloat16 — [config.yaml](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/config.yaml)
- Reward: format reward (1.0 for full `<think>…</think>\n<answer>…</answer>` match, else 0.1 for think + 0.5 for answer) weighted by 0.1, plus answer reward 1.0 if each number is used once and the expression equals the target — [countdown_task.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/countdown_task.py)
- Results: README publishes no accuracy number. Maintainer NTT123 in issue #7 (6 May 2025): "training for around 500 steps usually reaches an eval accuracy of about 60%". User lonelydancer: 0.72 at `ckpt_004900.pt` after 4 days. User fan365: 12 days / ~12,000 steps on one 4090, mean reward plateaued at 0.7 by step 2,000 — [issue #7](https://github.com/policy-gradient/GRPO-Zero/issues/7)

**TinyZero (Jiayi-Pan/TinyZero)**
- 13.3k stars, 1.6k forks, 74 open issues, 9 open PRs, Apache-2.0, 156 commits; README carries a deprecation notice ("no longer actively maintained") pointing to veRL — [repo page](https://github.com/Jiayi-Pan/TinyZero)
- It is a fork-style layer on veRL, not from scratch: dependencies are vLLM 0.6.3, Ray, veRL (editable), FlashAttention 2, wandb, PyTorch 2.4.0, Python 3.9 — [repo page](https://github.com/Jiayi-Pan/TinyZero)
- Tasks: Countdown and multiplication. Models: Qwen2.5-0.5B, Qwen2.5-3B base, and a Qwen2.5-3B-Instruct ablation — [repo page](https://github.com/Jiayi-Pan/TinyZero)
- Hardware: single GPU "works for models up to 1.5B"; 3B+ needs two GPUs (rollout tensor-parallel size 2). README states Qwen2.5-0.5B base "fails to learn reasoning". Cost claim: aha moment "for under $30" — [repo page](https://github.com/Jiayi-Pan/TinyZero)
- The OOM workaround documented is `critic.model.enable_gradient_checkpointing=True`, i.e. the training config includes a critic model — [repo page](https://github.com/Jiayi-Pan/TinyZero)
- README gives no accuracy numbers; results are only in a linked W&B log and Twitter thread — [repo page](https://github.com/Jiayi-Pan/TinyZero)

**nano-aha-moment (McGill-NLP/nano-aha-moment)**
- 651 stars, 60 forks, 4 issues, 1 PR, MIT, 98 commits; authors Kazemnejad, Aghajohari, Sordoni, Courville, Reddy — [repo page](https://github.com/McGill-NLP/nano-aha-moment)
- Self-description: "Single File, Single GPU, From Scratch, Efficient, Full Parameter Tuning library for 'RL for LLMs'"; notebook `nano_r1.ipynb` + `nano_r1_script.py` + `notebooks/checkpoint_playground.ipynb`; two-part YouTube lecture series — [repo page](https://github.com/McGill-NLP/nano-aha-moment)
- Hardware: single 80 GB GPU or multi-GPU; batch table tuned for 4x A100 80 GB; multi-GPU and 7B support plus experimental VinePPO added June 2025; "Full evaluation suite" still an unchecked TODO — [repo page](https://github.com/McGill-NLP/nano-aha-moment)
- Dependencies imported: vllm, transformers, deepspeed, datasets, wandb — [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py)
- Defaults: `Qwen/Qwen2.5-3B` (base, not Instruct), lr 1e-6, KL coeff 0.001, temperature 1.0, 1,000 iterations, 64 episodes/iteration, 4 generations per sample, 1,024 response tokens, grad clip 1.0, DeepSpeed ZeRO-2 bf16, gradient checkpointing — [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py)
- Algorithm switch: `--algorithm {grpo, vineppo}`; loss is `-logps * advantages` + KL penalty vs a frozen reference model; no PPO ratio clipping — [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py)
- Reward: format reward (0 / 0.5 / 1.0) + equation reward (0 / 1), max 2.0 — [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py)
- Eval: 500-example held-out split (`test_size=500, seed=42`), every 25 iterations, temperature 0.3 — [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py)
- Result: released checkpoint `McGill-NLP/nano-aha-moment-3b` at "roughly 60% accuracy on the CountDown task" — [repo page](https://github.com/McGill-NLP/nano-aha-moment); the HF model card itself reports no accuracy, baseline, hardware or training time — [model card](https://huggingface.co/McGill-NLP/nano-aha-moment-3b)

**simple_GRPO (lsdefine/simple_GRPO)**
- 1,724 stars, 134 forks, 38 open issues, Apache-2.0, created 2025-02-10, last push 2025-11-21 — [GitHub search API](https://api.github.com/search/repositories?q=grpo+in:name,description+stars:%3E60&sort=stars&per_page=60)
- Qwen2.5-3B and 7B on GSM8K; loss follows TRL's; reference model runs in a separate `ref_server.py`; needs at least two GPUs (reported 2x A800 80 GB); DeepSpeed ZeRO-2; vLLM variant; variants include regroup, Triton loss, REINFORCE++ — [repo page](https://github.com/lsdefine/simple_GRPO)
- Reported: 3B 60 steps in 12m34s, accuracy above 60% after 5 steps, peak near 70%; 7B 60 steps in 16m40s, accuracy above 90% (training-rollout accuracy on GSM8K, not a held-out eval). Authors point to successor framework LSRL (July 2025) — [repo page](https://github.com/lsdefine/simple_GRPO)

**tiny-grpo (open-thought/tiny-grpo)**
- 349 stars, 44 forks, 2 issues, 3 PRs, Apache-2.0, 5 commits; files `train.py`, `loss.py`, `replay_buffer.py`; Llama-3.2-3B; README reports no results, reward design, or eval — [repo page](https://github.com/open-thought/tiny-grpo)

**microgrpo (superlinear-ai/microgrpo)**
- 46 stars, MIT, 6 commits; ~300-line single file in NumPy + autograd; not an LLM — a small policy network on simplified Battleship; average score ~15% to ~50% over 2,000 iterations — [repo page](https://github.com/superlinear-ai/microgrpo)
- Notable because it is the one minimal repo that documents algorithm variants side by side: Dr. GRPO (no per-group std normalisation), Apple LOOP (leave-one-out advantage, no KL), Mistral Magistral (per-batch advantage normalisation) — [repo page](https://github.com/superlinear-ai/microgrpo)

**Minimal-GRPO (Bharath2/Minimal-GRPO)**
- LLaMA-3.2 / Qwen2.5 on GSM8K and MathExpr; GRPO with PPO-style clipping + KL + reference model; LoRA via PEFT; also an evolution-strategies (ES) trainer; depends on transformers + accelerate; no results, hardware, or eval methodology reported — [project page](https://bharath2.github.io/Minimal-GRPO)

**Mini-R1 (Philipp Schmid blog, 30 Jan 2025)**
- Qwen2.5-3B-Instruct on Countdown via TRL `GRPOTrainer` (trl 0.14.0) + vLLM + DeepSpeed; notebook uses Q-LoRA on 1x L4 (one step took over 20 minutes); distributed run on 4x H100, 450 steps in ~6 hours; lr 5e-7, KL beta 0.001, 8 generations — [blog](https://www.philschmid.de/mini-deepseek-r1)
- Reported success rate: ~25% at 100 steps, ~40% at 200, ~50% at 450 — [blog](https://www.philschmid.de/mini-deepseek-r1)

**Unsloth / HF course notebooks (context)**
- Unsloth ships free-Colab LoRA GRPO notebooks (Llama 3.1 8B, Qwen3 4B "Advanced GRPO", GSM8K reward-function tutorial); the HF LLM course has an Unsloth GRPO exercise for a free T4 — [Unsloth notebooks](https://unsloth.ai/docs/get-started/unsloth-notebooks), [Unsloth GRPO tutorial](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/tutorial-train-your-own-reasoning-model-with-grpo), [HF course ch. 12.6](https://huggingface.co/learn/llm-course/en/chapter12/6)

**Larger / newer context (not minimal)**
- datawhalechina/agentic-rl-lab (created 2026-07-06, 1.8k stars, Apache-2.0): tutorial chapters covering GRPO, GSPO, DAPO and others with loss variants `importance_sampling`, `ppo`, `cispo`; uses Qwen3.5-4B and trains remotely through a hosted Train API, so it is not a local single-GPU from-scratch codebase — [repo page](https://github.com/datawhalechina/agentic-rl-lab)
- Other high-star GRPO repos are frameworks or non-LLM-reasoning work: ms-swift (16.3k), OpenPipe/ART (10.9k), flow_grpo, DanceGRPO — [GitHub search API](https://api.github.com/search/repositories?q=grpo+in:name,description+stars:%3E60&sort=stars&per_page=60)

### Inferences
- TinyZero's training is almost certainly actor-critic PPO via veRL rather than GRPO (a `critic.model` config key exists and veRL's own docs name only PPO), but the README fetched does not state the algorithm.
- GRPO-Zero is the only repo combining (a) no transformers/vLLM, (b) Countdown, (c) a 24 GB path. Its nearest neighbour in spirit, nano-aha-moment, needs 80 GB and three heavy libraries.
- GRPO-Zero's "a few hours on an A40" README claim and the ~60% at ~500 steps maintainer claim are the only author-side numbers; neither is backed by a logged run, a seed count, or a base-model baseline.

### Gaps
- Last-commit dates for TinyZero, nano-aha-moment, tiny-grpo, microgrpo and Minimal-GRPO were not shown on the fetched pages and were not retrieved through the API.
- TinyZero's reward values and accuracy curves (W&B log, X thread) were not opened; the `OLD_README.md` fetch returned veRL's README content, not TinyZero's.
- Tiny-GRPO (fangyuan-ksgk), nph4rd/grpo, paulkroe's GRPO project, the aburkov notebook, and Karpathy nanochat's RL loop surfaced in search but were not opened — [search hit list: Tiny-GRPO](https://uithub.com/fangyuan-ksgk/Tiny-GRPO), [nph4rd/grpo](https://github.com/nph4rd/grpo), [paulkroe](https://paulkroe.github.io/projects/en/grpo). UNVERIFIED beyond their one-line descriptions.
- The GitHub search listing was truncated after 18 of 87 results; lower-star minimal repos may be missing.
- No Hacker News / Reddit threads were retrieved.

## 2. Which features are missing across these repos?

### Takeaway
Against the checklist, GRPO-Zero has none of: resume, LoRA, second task, algorithm switches, baseline/multi-seed eval, ablations, preemption handling, inference script, or tests. No single minimal repo combines resume + LoRA + variant switches + a seeded eval harness; each has at most one or two, and none reports multi-seed results or a base-model baseline in its README.

### Cited Findings

Feature matrix (Y = present, N = absent in fetched source/README, ? = not stated):

| Feature | GRPO-Zero | nano-aha-moment | TinyZero | simple_GRPO | tiny-grpo | Minimal-GRPO |
|---|---|---|---|---|---|---|
| Resume incl. optimizer state | N | Y (DeepSpeed ckpt) | ? (veRL) | ? | ? | ? |
| RNG state in checkpoint | N | partial (numpy sampler replayed; no torch/CUDA RNG) | ? | ? | ? | ? |
| LoRA/PEFT | N | N | ? | ? | ? | Y |
| More than one task | N (Countdown) | N (Countdown) | Y (Countdown, multiplication) | N (GSM8K example) | ? | Y (GSM8K, MathExpr) |
| KL on/off | N (hard-removed) | coefficient only | ? | mentioned as experiment | ? | KL always on |
| Ratio clipping | N | N | ? | ? | ? | Y |
| Dr. GRPO / GSPO switches | N | N (has VinePPO switch) | N | N (has REINFORCE++) | N | N |
| Held-out eval | 128 examples, sampled | 500 examples, T=0.3 | ? | none described | none | none described |
| Base-model baseline reported | N | N | N in README | N | N | N |
| Multiple seeds / ablations | N | N | Instruct-vs-base ablation only | N | N | N |
| Spot/preemption handling | N | N (resume exists, no signal handling described) | N | N | N | N |
| Inference/demo script | N | Y (checkpoint playground notebook) | ? | ? | N | ? |
| Tests | N | N | `tests/` dir inherited from veRL | N | N | ? |

Sources for the table rows: [GRPO-Zero train.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/train.py), [GRPO-Zero grpo.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/grpo.py), [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py), [nano-aha-moment repo](https://github.com/McGill-NLP/nano-aha-moment), [TinyZero repo](https://github.com/Jiayi-Pan/TinyZero), [simple_GRPO repo](https://github.com/lsdefine/simple_GRPO), [tiny-grpo repo](https://github.com/open-thought/tiny-grpo), [Minimal-GRPO page](https://bharath2.github.io/Minimal-GRPO)

GRPO-Zero specifics:
- Checkpointing saves weights only: `torch.save(model.state_dict(), output_file)` every `ckpt_save_interval` steps to `ckpt_{step:06d}.pt`. Optimizer state, step counter and RNG state are not saved, and there is no code path to load a checkpoint; the script always starts from `pretrained_model_path` — [train.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/train.py)
- Seeding: only `torch.random.manual_seed(random_seed)`; the DataLoader `torch.Generator` is not explicitly seeded; numpy and Python `random` are not seeded — [train.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/train.py)
- Eval: `evaluate()` reuses the training `rollout` with one answer per question on the last `test_size` rows of the parquet file, `max_gen_len * 2`, metric = mean `answer_reward`; since rollout has no temperature parameter this is sampled (T=1.0), not greedy. No `model.eval()` call in `evaluate()` — [train.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/train.py), [grpo.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/grpo.py)
- Train/test split is positional (last N rows), with no de-duplication of equivalent problems across the split — [countdown_task.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/countdown_task.py); PR #14 adds a "canonical-key split meant to eliminate cross-set leakage", i.e. a contributor considered leakage a real problem — [PR #14](https://github.com/policy-gradient/GRPO-Zero/pull/14)
- Logging: TensorBoard only (loss, mean/std reward, train/eval success rate, format reward, grad norm, entropy, response length, sample text); no wandb — [train.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/train.py)
- Mixed precision: dtype from config (default bfloat16), `torch.autocast` in rollout, logits cast to float32 before the loss, no GradScaler; `torch.cuda.synchronize()` and `torch.cuda.empty_cache()` are called unconditionally, so CPU/MPS runs are not supported as written — [train.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/train.py), [grpo.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/grpo.py)
- Reported `loss` is only the last micro-batch's scaled loss, not the batch loss — [grpo.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/grpo.py)
- `MemoryEfficientAdamW`: Adam moments live on CPU as float32 in pinned memory, copied to GPU and back per parameter each step with `non_blocking=True`; it does not override `state_dict`/`load_state_dict` — [optimizer.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/optimizer.py)

Reward-function safety:
- GRPO-Zero runs `eval(answer_content, {"__builtins__": None}, {})` on model output after a regex allowlist `^[0-9+\-*/() ]+$` and a number-multiset check, inside a bare `except:` — [countdown_task.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/countdown_task.py)
- nano-aha-moment uses the same pattern, `eval(equation, {"__builtins__": None}, {})`, behind a character allowlist — [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py)
- Mini-R1's `equation_reward_func` also uses `eval()` with `__builtins__` set to None after a character whitelist — [blog](https://www.philschmid.de/mini-deepseek-r1)

### Inferences
- The `eval()` pattern is shared lineage (TinyZero -> Mini-R1 -> nano-aha-moment -> GRPO-Zero). The allowlist blocks names and attribute access, so arbitrary code execution is not reachable, but `**` passes the filter (two `*` characters), so an answer like `9**9**9` can hang or exhaust memory in the reward worker; there is no timeout. The number-multiset check limits this in practice because operands must equal the given numbers, yet `a**b**c` with the given numbers still passes that check. Replacing `eval` with an `ast`-based arithmetic evaluator is a small, defensible, and apparently un-done improvement in all four codebases.
- Resume for GRPO-Zero's 24 GB path is non-trivial rather than a one-liner: the CPU-resident pinned float32 optimizer state has no custom `state_dict`, and the non-blocking copy-back means a save immediately after `step()` should synchronise first. This makes "exact resume (weights + optimizer + step + RNG) verified by a bit-identical-continuation test" a genuinely new contribution relative to upstream.
- Because GRPO-Zero evaluates by sampling at T=1.0 on 128 problems with a partly unseeded pipeline, its eval number has a binomial standard error of roughly 4 points at 60% and is not reproducible run to run; a greedy or fixed-seed eval on a larger, de-duplicated set with a base-model row would be new.
- No minimal repo publishes a controlled ablation (KL on/off, std normalisation on/off, clipping on/off, LoRA vs full) on the same task and budget. microgrpo documents such variants but only on a toy non-LLM policy.
- Spot/preemptible training is not addressed anywhere surveyed; nano-aha-moment's resume would make it possible but nothing handles SIGTERM or uploads checkpoints.

### Gaps
- Whether TinyZero (via veRL), simple_GRPO, tiny-grpo and Minimal-GRPO save optimizer state or support resume was not checked in source; cells marked "?".
- Target modules, rank defaults and VRAM savings of the LoRA fork `euijinrnd/GRPO-Zero-LoRA` are not stated in its README (see Q3).
- I did not verify by execution that `9**9**9`-style inputs hang the GRPO-Zero reward function; this is reasoning from the quoted regex and `eval` call.

## 3. What do issues, forks and PRs show about demand and known bugs?

### Takeaway
GRPO-Zero's maintainer has merged nothing since April 2025, while users keep asking for the same things: expected accuracy/training time, PPO clipping and importance sampling, more tasks (GSM8K), LoRA, and a proper eval split. All of these exist only as unmerged PRs or low-star forks.

### Cited Findings
- GRPO-Zero has 14 issues+PRs in total (7 issues, 7 PRs by the API listing); last upstream push 2025-04-18 — [issues API](https://api.github.com/repos/policy-gradient/GRPO-Zero/issues?state=all&per_page=100), [repo API](https://api.github.com/repos/policy-gradient/GRPO-Zero)
- Results/time demand: #7 "what is the eval acc? and how long it takes?" (open, May 2025) and #8 "how long does it to generate satisfying result" — after 2 hours on an A100 the model still failed 8,2,3,1 -> 24 — [issue #7](https://github.com/policy-gradient/GRPO-Zero/issues/7), [issue #8](https://github.com/policy-gradient/GRPO-Zero/issues/8)
- Algorithm-fidelity demand: #4 "No importance sampling weights?" (Apr 2025); maintainer reply: "the first PPO update has an importance sampling weight of 1 … Because we are only doing one update step, we can skip the weighting part completely." #13 "PPO_clip policy and IS are not found in GRPO_ZERO" (open, 2026-05-26, no reply) argues the code is not GRPO. #9 "Any plan for ppo ?" (open, Sep 2025, no reply) — [issue #4](https://github.com/policy-gradient/GRPO-Zero/issues/4), [issues API](https://api.github.com/repos/policy-gradient/GRPO-Zero/issues?state=all&per_page=100)
- Known bug: #5 "May pin_memory cause some error for training?" — CUDA "invalid argument" in the optimizer step, fixed by disabling `pin_memory` in `MemoryEfficientAdamW`; still open — [issues API](https://api.github.com/repos/policy-gradient/GRPO-Zero/issues?state=all&per_page=100)
- Correctness questions (closed): #11 whether `num_target_tokens` computed over the full batch is wrongly used inside micro-batches; #10 why `self.scaling` was removed from attention versus the HF Qwen2 implementation; #1 pyarrow dataset read error — [issues API](https://api.github.com/repos/policy-gradient/GRPO-Zero/issues?state=all&per_page=100)
- Task demand: PR #12 (open, 2026-04-12) adds GSM8K and generalises `MiniBatch`; PR #3 (closed unmerged, 2025-04-19) proposed dataset base classes, GSM8K, greedy and beam search; issues #2 and #6 ask for vision / Qwen-VL support — [issues API](https://api.github.com/repos/policy-gradient/GRPO-Zero/issues?state=all&per_page=100)
- PR #14 (open, 2026-07-06, by Alidadei, no maintainer response): hook-based `train_v2.py`, warmup-cosine LR, entropy bonus, optional KL against a frozen reference model, early stopping, three eval suites (legacy 500 questions, "V2 canonical-disjoint" 1,000 questions, order-robustness 200x8), a leakage-free split script, a smoke test, 65 changed files. Its commit message cites "SOTA recipe: warmup_cosine + entropy bonus, test 0.486" — [PR #14](https://github.com/policy-gradient/GRPO-Zero/pull/14)
- Forks with their own work (from the first 19 of 101 forks returned): `euijinrnd/GRPO-Zero-LoRA` (3 stars, pushed 2025-10-25, LoRA toggle with rank/alpha/dropout in config, adds `train_wandb.py`, no results reported); `MirrorMoon/GRPO-Zero-Vision` (pushed 2025-10-30); `bansalsh-umich/eecs553-grpo-dafny` (course project, Dafny code generation, pushed 2025-12-11); `stefanik12/grpo-self-training` (pushed 2025-08-29); `hkxIron/GRPO-Zero` (pushed 2026-02-10) — [forks API](https://api.github.com/repos/policy-gradient/GRPO-Zero/forks?sort=stargazers&per_page=100), [GRPO-Zero-LoRA](https://github.com/euijinrnd/GRPO-Zero-LoRA)
- TinyZero has 74 open issues and 9 open PRs and is explicitly unmaintained; nano-aha-moment has 4 issues / 1 PR and lists "Full evaluation suite" as an open TODO; simple_GRPO has 38 open issues and lists all-correct/all-wrong groups and long-CoT memory as known limitations — [TinyZero](https://github.com/Jiayi-Pan/TinyZero), [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment), [simple_GRPO](https://github.com/lsdefine/simple_GRPO)

### Inferences
- PR #14 is the closest existing overlap with a "GRPO-Zero plus experiment harness" project: it already covers optional KL, LR schedule, entropy bonus, a de-duplicated split and larger eval sets. It does not, from its description, cover resume, LoRA, ratio clipping / multi-epoch updates, Dr. GRPO or GSPO switches, multi-seed reporting, preemption, or an inference script. A student should read it before claiming novelty on eval-split or KL-toggle work.
- PR #14's 0.486 on a leakage-free 1,000-question split versus the maintainer's ~0.60 on the positional 128-row split suggests the upstream eval number may be inflated by leakage and/or small-sample noise. The two figures come from different recipes and splits, so this is suggestive only.
- The repeated IS/clip questions (#4, #9, #13) show users want a real PPO-clip path with more than one update per rollout batch; upstream's single-update design makes the ratio identically 1, so adding clipping only becomes meaningful together with multi-epoch updates.
- The LoRA fork has 3 stars and no reported numbers, so "LoRA vs full fine-tuning on Countdown, same budget, measured" remains unpublished in this lineage.

### Gaps
- Only the first ~19 of 101 GRPO-Zero forks were inspected (response truncated); more substantive forks may exist.
- The API-reported open-issue count (10) and the page count (8 issues + 2 PRs) agree, but the type column for a few items in the fetched issue list could not be double-checked individually.
- Contents of PR #14's eval JSON files and its per-config results table were not read; 0.486 is taken from a commit message.
- Issues/PRs of TinyZero, nano-aha-moment, simple_GRPO and tiny-grpo were not opened individually.
- No X/Twitter, Hacker News or Reddit discussion was retrieved.

## 4. Baseline numbers for Qwen2.5-3B (and 0.5B/1.5B) on Countdown before and after GRPO

### Takeaway
Post-training numbers cluster around 50-72% single-sample accuracy for Qwen2.5-3B on 3-4 number Countdown, but protocols differ in every source (base vs Instruct, sampled vs greedy, 64 to 500 eval problems, different splits). A clean, same-protocol base-model baseline is almost absent: the only explicit before/after pair found is a self-reported community model card (7.8% -> 64.1%, n=64).

### Cited Findings

| Source | Model | Before | After | Protocol |
|---|---|---|---|---|
| GRPO-Zero maintainer, issue #7 | Qwen2.5-3B-Instruct | not given | ~60% at ~500 steps | 128-row eval, sampled |
| GRPO-Zero user, issue #7 | Qwen2.5-3B-Instruct | not given | 72% at step 4,900 (4 days) | same |
| GRPO-Zero PR #14 | Qwen2.5-3B-Instruct | not given | 0.486 test | leakage-free split, 1,000 questions (per commit message) |
| nano-aha-moment | Qwen2.5-3B base | not given | ~60% | 500 held-out, T=0.3 |
| Mini-R1 | Qwen2.5-3B-Instruct | not given | ~25% @100, ~40% @200, ~50% @450 steps | TRL, 4x H100, ~6 h |
| Cogito-3B card | Qwen2.5-3B base | 7.8% | 64.1% | pass@1 greedy, n=64, TRL + vLLM, 4x A100 80 GB |
| leon2k2k2k card | Qwen2.5-3B base | add/sub pass@10 54% | add/sub pass@10 94%; pass@1 80.2% (3 nums), 44.1% (4 nums); needs-multiplication 0% | 300 held-out, 10 samples, T=0.7, 300 iterations, one H100, nano-aha-moment code |
| Park, Kaur, Arora (arXiv 2512.01775) | Qwen2.5 1.5B / 3B / 7B | not reported numerically | Pass@32: n=3 1.00/1.00/1.00; n=4 0.94/0.95/0.98; n=5 (held out) 0.68/0.68/0.75; n=6 0.41/0.45/0.45 | 32 samples, T=0.6, 3 seeds, unstable runs discarded |

- Row sources: [issue #7](https://github.com/policy-gradient/GRPO-Zero/issues/7); [PR #14](https://github.com/policy-gradient/GRPO-Zero/pull/14); [nano-aha-moment repo](https://github.com/McGill-NLP/nano-aha-moment) and [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py); [Mini-R1 blog](https://www.philschmid.de/mini-deepseek-r1); [Cogito-3B card](https://huggingface.co/Bluebox85033/cogito-3b); [leon2k2k2k card](https://huggingface.co/leon2k2k2k/qwen2.5-3b-countdown-grpo); [arXiv 2512.01775 HTML](https://arxiv.org/html/2512.01775)
- Park et al. use reward 0.1 for format + 0.9 for a correct expression, train on n in {3,4} for one epoch, and report averages over "successful seeds" only — [arXiv 2512.01775 HTML](https://arxiv.org/html/2512.01775)
- Qwen2.5-0.5B: TinyZero README states the 0.5B base model "fails to learn reasoning" in its setup; single-GPU operation is said to work up to 1.5B — [TinyZero](https://github.com/Jiayi-Pan/TinyZero)
- GRPO-Zero long-run plateau: mean reward stalled at ~0.7 from step 2,000 through ~12,000 steps (12 days, one 4090) — [issue #7](https://github.com/policy-gradient/GRPO-Zero/issues/7)
- A CountDown community checkpoint for 0.5B exists (`svilupp/tinyzero-countdown-qwen2.5-0.5b`), surfaced in search only — [HF repo](https://huggingface.co/svilupp/tinyzero-countdown-qwen2.5-0.5b/tree/main)

### Inferences
- Realistic expectation for a GRPO-Zero fork: roughly 50-60% single-sample accuracy after ~500 steps, plateauing near 70% with much longer training. Wall-clock reports conflict with the README: "a few hours on an A40" versus users reporting 4 days to step 4,900 (about 70 s/step, hardware unstated) and 12 days for 12,000 steps on a 4090 (about 86 s/step). At those rates 500 steps is roughly 10-12 hours on a 24 GB card.
- No source reports a base-model baseline for Qwen2.5-3B-**Instruct** on Countdown under GRPO-Zero's prompt and eval. Measuring it (plus a multi-seed after-training number on a de-duplicated split) would fill a real hole.
- The leon2k2k2k card's 0% on multiplication-requiring problems after 300 GRPO iterations indicates that aggregate accuracy hides a strong per-operation skew; an eval harness that stratifies by number count and required operators would be more informative than the single scalar every minimal repo logs.
- The Cogito-3B and leon2k2k2k cards are self-reported single runs on small sets; treat as indicative, not as benchmarks.

### Gaps
- No numeric before/after pair was found for Qwen2.5-0.5B or 1.5B at single-sample accuracy; Park et al. give only Pass@32 after training for 1.5B.
- TinyZero's own Countdown curves (W&B log / X thread) were not retrieved, so its PPO result for Qwen2.5-3B is UNVERIFIED here.
- Park et al.'s appendix (framework, step count, GPUs, eval-set size) was truncated in the fetch.
- Dates for the Cogito-3B and leon2k2k2k cards are not stated on the cards; Cogito's BibTeX says 2026.
- Hardware for the "0.72 at step 4,900 in 4 days" GRPO-Zero report is not stated.
- Stanford CS224R project reports that train on Countdown surfaced in search but were not opened — [example](https://cs224r.stanford.edu/projects/pdfs/cs224r_project_final.pdf).

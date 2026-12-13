# Candidate tasks, reward functions, and engineering/efficiency features for extending a minimal from-scratch GRPO codebase (state as of December 2026)

Research notes. Every cited finding was read from the linked page during this session unless tagged otherwise. Tags used:
- [SNIPPET] = taken from a search-result summary only, the page itself was not opened.
- [STUDENT] = course project or personal blog, single run, not peer reviewed.
- [CALC] = my own arithmetic from cited numbers.
- [UNVERIFIED] = from background knowledge, not confirmed against a source in this session.

Baseline facts about the upstream codebase (GRPO-Zero), used throughout:
- Dependencies are only `tokenizers` and `pytorch`; no `transformers` or vLLM. Model is Qwen2.5-3B-Instruct; license Apache-2.0; about 1.9k stars. Default config targets a single A40 48GB, "a few hours" to good results; a `config_24GB.yaml` supports 24GB GPUs by offloading the optimizer to CPU. No accuracy figure is given in the README. — [GRPO-Zero README](https://github.com/policy-gradient/GRPO-Zero)
- `config.yaml`: dtype bfloat16, `batch_size: 256`, `num_questions_per_batch: 32` (so 8 answers per question [CALC]), `micro_batch_size: 2`, `max_gen_len: 1024`, `max_prompt_len: 256`, `learning_rate: 1.0e-5`, `max_grad_norm: 1.0`, `weight_decay: 0.0`, `test_size: 128`, `eval_interval: 10`, `ckpt_save_interval: 100`, `skip_unfinished_episodes: false`, `memory_efficient_adamw: false`, `random_seed: 1337`. — [GRPO-Zero config.yaml](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/config.yaml)
- Algorithm variations already in upstream: token-level policy gradient loss, KL term removed (no reference network), optional overlong-episode filtering. — [GRPO-Zero README](https://github.com/policy-gradient/GRPO-Zero)

## Which tasks with automatically checkable answers are used for small-scale RL reasoning experiments?

### Takeaway
Countdown is the de facto "hello world" (GRPO-Zero, TinyZero, nano-aha-moment, Mini-R1, many CS224R projects), with Qwen2.5-3B reaching roughly 50-60% in published single-run write-ups. The best-documented alternatives at exactly this model size are the Reasoning Gym tasks: its NeurIPS 2025 paper trains Qwen2.5-3B-Instruct with GRPO and reports per-category baselines and gains, including a mini-Sudoku curriculum result. Multi-digit multiplication and GSM8K have small-model RL numbers too, but only for 0.5B-1.5B models with LoRA.

### Cited Findings

Countdown
- Dataset `Jiayi-Pan/Countdown-Tasks-3to4`: 490,364 rows, one `train` split, 2 columns (`target` int 10-100, `nums` list of 3-4 ints), 2.85 MB Parquet. No license is stated; the dataset README is empty. — [HF dataset page](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)
- GRPO-Zero reward: answer reward 1.0 if the expression uses each given number exactly once and evaluates to the target within 1e-5, else 0.0; total = `format_reward * 0.1 + answer_reward`. — [GRPO-Zero countdown_task.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/countdown_task.py)
- nano-aha-moment (McGill-NLP, MIT license, single file, "No RL Library"): reports "~60% Accuracy on CountDown Task" for a 3B model; runs on a "Single 80G GPU"; training time not reported; no 0.5B/1.5B numbers. — [nano-aha-moment README](https://github.com/McGill-NLP/nano-aha-moment)
- Mini-R1 (Qwen2.5-3B-Instruct, TRL GRPO, 4x H100 80GB, one GPU reserved for vLLM): format learned by about step 50; about 25% success at step 100, 40% at step 200, 50% at step 450; 45-60 s per step with 8 generations per sample; about 6 hours for 450 steps. Initial lr 1e-6 / beta 0.04 became unstable after about 150 steps; final lr 5e-7, beta 0.001. From about step 200 the model shifted from verbal reasoning to a "programmatic" trial-and-check style. — [Mini-R1 blog](https://huggingface.co/blog/open-r1/mini-r1-contdown-game)
- TinyZero (Countdown and multiplication, built on veRL + vLLM + ray, Apache-2.0, 13.3k stars, now deprecated in favor of veRL): "For Qwen2.5-0.5B base, we know it fails to learn reasoning"; single GPU works for models up to about 1.5B, 3B+ needs 2 GPUs in that stack; claims the "Aha moment" for "< $30"; no accuracy numbers in the README. — [TinyZero README](https://github.com/Jiayi-Pan/TinyZero)
- Stanford CS224R projects on Countdown with Qwen2.5-0.5B report pass@1 between about 50% and 0.716 depending on method, usually after an SFT warm start (one reports a ceiling of 52.75%; one reports pass@1 0.680 / pass@16 0.840; one reports a GRPO variant at pass@1 0.716 / pass@16 0.860, 5.5% over vanilla GRPO). [SNIPPET][STUDENT] — [CS224R project list result](https://cs224r.stanford.edu/projects/pdfs/Timothy%20Yu%20Yash%20Ranjith%20submission_416252642/CS224R_Final_Paper.pdf)

Multiplication / arithmetic
- Qwen2-1.5B with LoRA on 3-digit x 3-digit multiplication (n=3000): base 3.9%, vanilla full-token GRPO 4.4%, S-GRPO 22.9%, T-SPMO 70.0%. On SVAMP (n=300): base 45.0%, GRPO 46.7%, S-GRPO 70.3%, T-SPMO 71.6%. Hardware: one partitioned A100 40GB, float32. — [Lee and Tong, arXiv 2504.20834](https://arxiv.org/html/2504.20834v1)
- Reasoning Gym "Arithmetic" category, Qwen2.5-3B-Instruct: baseline 89.7 -> 96.0 Acc@3 after GRPO (+6.3). — [Reasoning Gym paper](https://arxiv.org/html/2505.24760v2)

GSM8K
- Qwen2.5-3B-Instruct on GSM8K (8-shot CoT): 76.2 baseline, 76.7 after Reasoning Gym math RL (+0.5), i.e. near saturation for the 3B model. On MATH (0-shot CoT) 48.5 -> 58.2 (+9.7). — [Reasoning Gym paper](https://arxiv.org/html/2505.24760v2)
- Qwen2.5-0.5B with LoRA (SFT r=32 then GRPO r=16, alpha=32) on a Colab T4/L4: base 24.39% on 660 GSM8K test items; after SFT 31.36%; 200-step GRPO over 3 seeds mean 37.78% +/- 2.61%; 1,000-step run (full 7,473-example train set) 49.70%. [STUDENT] — [Binary Beats Tiered blog](https://tripathysagar.github.io/sagaTrip/13_grpo-reward-design.html)
- A community model card reports 0.305 GSM8K (4-shot) for the Qwen2.5-0.5B base model. [SNIPPET] — [HF community card](https://huggingface.co/towardtype1/qwen2.5-0.5b-gsm8k)

Sudoku / mini-Sudoku, games, logic, algorithmic, code (all via Reasoning Gym, Qwen2.5-3B-Instruct, GRPO)
- Intra-domain Acc@3, baseline -> trained: Algebra 5.0 -> 16.7; Algorithmic 52.3 -> 59.7; Arithmetic 89.7 -> 96.0; Cognition 40.3 -> 42.3; Games 0.0 -> 3.3. — [Reasoning Gym paper](https://arxiv.org/html/2505.24760v2)
- Curriculum experiments (baseline / no curriculum / curriculum): Mini Sudoku with 8-10 empty cells 0.00 / 6.67 / 20.00; Spell Backwards (word length 4) 12.00 / 30.00 / 70.67; Count Primes (range 100-500) 12.00 / 4.00 / 30.67. Curriculum advanced when accuracy exceeded 70% over 20 steps. — [Reasoning Gym paper](https://arxiv.org/html/2505.24760v2)
- Cross-domain transfer exists: training on Algorithmic raised Algebra 23.83 -> 52.89 and Geometry 0.83 -> 23.17; small declines on ARC (-2.3, -2.2). — [Reasoning Gym paper](https://arxiv.org/html/2505.24760v2)
- Code-output style tasks are the steepest "difficulty cliff" for frontier models (o3-mini -71.9% easy->hard on the code category), so they are hard, not easy, targets. — [Reasoning Gym paper](https://arxiv.org/html/2505.24760v2)
- The paper's total compute was roughly 1,500 A6000 GPU-hours (Runpod); the math run used 800 GRPO steps; evaluation used 50 problems per set and three runs per category. — [Reasoning Gym paper](https://arxiv.org/html/2505.24760v2)

### Inferences
- Tasks rank by "headroom at 3B" roughly as: Arithmetic (89.7 baseline, little room), Algorithmic (52.3, moderate), Countdown (about 0 -> 50-60%, large visible gain), Algebra (5.0), mini-Sudoku and Games (0.0, gains are slow and need a curriculum). For a $50-150 budget, a task with a low-but-nonzero baseline and a fast learning curve (Countdown, spell-backwards, count-primes, easy multiplication) shows a result in a few hours; Games/Sudoku likely will not.
- GSM8K is a poor primary RL target for the 3B model (76.2 baseline, +0.5 after RL) but a reasonable held-out transfer check, and a reasonable training target for 0.5B (24% -> about 38-50%).
- Countdown has 490k instances while a GRPO-Zero run consumes 32 questions per step, so even 1,000 steps touch 32,000 questions (6.5% of the set) [CALC]; data size is never the constraint, and procedural generation would work equally well.
- Because the Countdown dataset has no stated license, generating Countdown instances procedurally (trivial to write, or via Reasoning Gym's Apache-2.0 generator) removes a licensing ambiguity.

### Gaps
- No published small-model RL result was found for Game of 24, Zebra puzzles, Knights and Knaves, or maze/shortest-path as individual tasks. Reasoning Gym reports results per category, not per task, in the portion of the paper read (the last 65k characters, including per-task appendix tables, were not read).
- Zero-shot per-task accuracies of Qwen2.5-0.5B/1.5B/3B on Reasoning Gym tasks were not found; the paper's zero-shot table covers frontier models only (o3-mini 63.5%, DeepSeek-R1 59.5%, etc.).
- Official Qwen2.5-Instruct GSM8K numbers for 0.5B/1.5B/3B exist in the Qwen2.5 technical report (arXiv 2412.15115) but the table was not read; only the 3B 8-shot figure (76.2, from the Reasoning Gym paper) is confirmed.
- The CS224R numbers come from search summaries; the PDFs could not be parsed, so setup details (steps, SFT warm start, wall-clock) are unconfirmed.
- Zero-shot Countdown accuracy of untrained Qwen2.5-3B-Instruct was not found as a stated number.

## What is reasoning-gym and similar procedural-task libraries; how hard is it to plug one in without heavy dependencies?

### Takeaway
Reasoning Gym is an Apache-2.0 Python library of 100+ procedural generators with built-in verifiers, published at NeurIPS 2025 (Datasets and Benchmarks). Its API is two calls (`create_dataset`, `score_answer`), so integration is a thin adapter; the uncertain part is its transitive dependency footprint, which was not confirmed.

### Cited Findings
- "Reasoning Gym: Reasoning Environments for Reinforcement Learning with Verifiable Rewards" (Stojanovski et al.), arXiv 2505.24760, NeurIPS 2025 Datasets and Benchmarks Track. Over 100 generators with adjustable difficulty and unlimited instances. — [arXiv abstract](https://arxiv.org/abs/2505.24760); [NeurIPS proceedings](https://papers.neurips.cc/paper_files/paper/2025/hash/528d56195a2c77c808494c86fa7c77ad-Abstract-Datasets_and_Benchmarks_Track.html)
- Category counts (Table 6, sum 102): Algebra 6, Algorithms 32, Arithmetic 11, Cognition (+ARC) 14, Code 2, Games 18, Geometry 4, Graphs 6, Induction 2, Logic 7. — [Reasoning Gym paper](https://arxiv.org/html/2505.24760v2)
- Repo: Apache-2.0; `pip install reasoning-gym` (PyPI may lag `main`); optional `pip install reasoning-gym[scoring]` for symbolic-math verification; Python >= 3.10; 1,355 commits, 1.6k stars. — [reasoning-gym repo](https://github.com/open-thought/reasoning-gym)
- API: `data = reasoning_gym.create_dataset('leg_counting', size=10, seed=42)`; each entry has `question`, `answer`, `metadata`; `data.score_answer(answer=..., entry=x)` returns a score in [0, 1] (1.0 for the reference answer). Task parameters are keyword arguments; a `composite` dataset mixes tasks by weight; `get_score_answer_fn` returns a scorer by dataset name. — [reasoning-gym repo](https://github.com/open-thought/reasoning-gym)
- The repo ships a `training/` directory with the paper's runs, `examples/verifiers`, a script exporting to a Hugging Face dataset with `question/answer/metadata` columns, and lists downstream users (Verifiers, Atropos, NVIDIA ProRL, PrimeIntellect SYNTHETIC-2). Countdown and Rubik's Cube are named as tasks with many valid solutions (so the verifier, not string match, decides correctness). — [reasoning-gym repo](https://github.com/open-thought/reasoning-gym)
- In the paper's training, reward = accuracy (1.0) + formatting (0.2); reported scores use the accuracy part only. — [Reasoning Gym paper](https://arxiv.org/html/2505.24760v2)
- A successor, Reasoning Core (arXiv 2603.02208, March 2026), describes Reasoning Gym as a state-of-the-art example and extends procedural generation to pre-training. [SNIPPET] — [arXiv 2603.02208](https://arxiv.org/html/2603.02208v1)

### Inferences
- Integration shape for a GRPO-Zero-style code base: one adapter class that (1) calls `create_dataset(name, size, seed, **cfg)`, (2) wraps `entry["question"]` in the existing `<think>/<answer>` prompt, (3) extracts the `<answer>` span and calls `score_answer`. That is on the order of 30-60 lines and adds one pip dependency.
- Two low-dependency options: (a) import the library at training time; (b) pre-generate JSONL offline with a fixed seed and vendor a tiny per-task verifier, keeping the training loop at `tokenizers` + `torch`. Option (b) fits a "minimal dependencies" story but loses `score_answer` for tasks with many valid answers unless the verifier is reimplemented.
- Seeded procedural generation gives exact train/eval separation (different seeds) and difficulty knobs for a curriculum, which the paper shows matters (mini-Sudoku 6.67 -> 20.00 with a curriculum).

### Gaps
- The exact runtime dependency list of `reasoning-gym` (e.g. sympy, pyyaml, task-specific packages) was not confirmed; the README states only Python >= 3.10. Check `pyproject.toml` before promising "no heavy dependencies".
- The current PyPI version number and release date were not found (the GitHub Releases section is empty).
- Whether individual task names such as `mini_sudoku`, `zebra_puzzles`, `knights_knaves`, `maze`, `shortest_path`, `puzzle24`, `code_io`, `products` exist under exactly those names was not confirmed; the README defers to `GALLERY.md`, which was not read. Mini Sudoku, Spell Backwards, Count Primes, Countdown and Rubik's Cube are confirmed to exist as tasks.
- Other procedural libraries (e.g. Verifiers environments, Atropos) were only seen as names; no details were collected.

## What is known about reward design pitfalls (partial credit, format rewards, reward hacking, unsafe eval) and safer alternatives?

### Takeaway
Evidence at this scale favors a binary correctness reward plus a small format bonus; graded partial credit has been observed to lose to binary or to be farmed. GRPO-Zero's verifier uses Python `eval` behind a character whitelist with builtins disabled, which blocks code execution but not resource-exhaustion inputs; no source was found that analyzes this, so the AST-evaluator recommendation is an engineering inference.

### Cited Findings
- GRPO-Zero format reward: 1.0 if the whole response matches `^<think>.*?<\/think>\n<answer>.*?<\/answer>$`; otherwise +0.1 for a `<think>` block and +0.5 for an `<answer>` block. Total reward = `format_reward * 0.1 + answer_reward`, so max 1.1 and a format-only response earns 0.1. — [GRPO-Zero countdown_task.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/countdown_task.py)
- GRPO-Zero answer check, in order: content must match `^[0-9+\-*/() ]+$`; `sorted(used_numbers) != sorted(numbers)` rejects wrong number usage; then `result = eval(answer_content, {"__builtins__": None}, {})`; accept if `abs(float(result) - float(target)) < 1e-5`. Exceptions are swallowed by a bare `except:`. — [GRPO-Zero countdown_task.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/countdown_task.py)
- Reasoning Gym's training used accuracy 1.0 + format 0.2. — [Reasoning Gym paper](https://arxiv.org/html/2505.24760v2)
- Binary vs tiered on GSM8K with Qwen2.5-0.5B (LoRA): binary (1/0) reached 35.91% vs 33.18% for a tiered scheme (8.0 correct+format, 3.2 correct without format, 1.6 + 1.2 x closeness for wrong+format, closeness = `max(0, 1 - |answer - gold| / max(|gold|, 1))`). The author only hypothesizes reward hacking; it was not directly observed. Different seeds were used for the two arms. [STUDENT] — [Binary Beats Tiered blog](https://tripathysagar.github.io/sagaTrip/13_grpo-reward-design.html)
- Same post: lr 1e-4 was "catastrophic" (26.82%) vs best 5e-5; skipping the SFT warm start gave 27.73%. [STUDENT] — [Binary Beats Tiered blog](https://tripathysagar.github.io/sagaTrip/13_grpo-reward-design.html)
- A CS224R Countdown project reports that with partial-credit format scoring, RLOO learned to emit correctly formatted tags in indefinite loops, collecting partial credit without doing arithmetic; GRPO with clipping (epsilon = 0.2) avoided this. [SNIPPET][STUDENT] — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Timothy%20Yu%20Yash%20Ranjith%20submission_416252642/CS224R_Final_Paper.pdf)
- Another Countdown project using an AST-based dense reward found sparse-reward RLOO collapsed near the format-only reward, while one dense variant (tau = 2) was the only RL method improving over the SFT initialization. [SNIPPET][STUDENT] — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Ahmed%20Sherif%20Ahmed%20Elbakry%20Mohamed%20submission_416130057/CS224R_Report.pdf)
- Countdown-Code (arXiv 2603.07084): when the model can edit the verifier file, Qwen2.5-3B-Instruct trained with RL only hacked about 60% of the time; Qwen2.5-7B-Instruct (SFT then RL) about 96% under greedy decoding; Llama-3.1-8B did not learn to hack. About 1.2% contaminated traces (of 15,599) in SFT data was enough to seed hacking. Hacking = proxy reward 1 with true reward 0. Recommendations: keep verifiers read-only and separate from model-writable content, filter SFT data on true reward, penalize verifier modification. — [Countdown-Code paper](https://arxiv.org/html/2603.07084)
- Mini-R1's author lists "reward functions may be exploitable" as one possible cause of the model's shift to brute-force enumeration instead of verbal reasoning. — [Mini-R1 blog](https://huggingface.co/blog/open-r1/mini-r1-contdown-game)
- Format-only rewards give early gains that then stall; format collapse was reported to persist even with up to 4x larger weights on a complex format. [SNIPPET] — [arXiv 2510.21853](https://arxiv.org/html/2510.21853v1); [arXiv 2505.19439](https://arxiv.org/html/2505.19439v1)

### Inferences
- The upstream `eval` path is not an arbitrary-code-execution hole: the whitelist admits only digits, `+ - * / ( )` and spaces, so no names, attributes, or calls can appear. Remaining weaknesses [UNVERIFIED, my analysis]: (1) `**` passes the whitelist (two `*` characters), so an expression like `9**9**9` can burn CPU/memory, limited only by the exactly-once number check and operand sizes; (2) `//` also passes, giving floor division the task does not intend; (3) float `/` plus a 1e-5 tolerance accepts non-exact results; (4) the bare `except:` hides verifier bugs and also catches `KeyboardInterrupt`; (5) deeply nested parentheses can hit the parser recursion limit.
- A safer verifier is small: `ast.parse(expr, mode="eval")`, walk the tree allowing only `Expression`, `BinOp` with `Add/Sub/Mult/Div`, and integer `Constant`, compute with `fractions.Fraction` for exact equality, reject division by zero, and cap expression length. This is roughly 30-40 lines, needs only the standard library, and closes items 1-3 above. No source was found measuring a difference in training outcome; the benefit is correctness and robustness, not accuracy.
- Reward-design options that follow from the evidence, in rough order of support: keep correctness binary; keep format weight small (0.1-0.2 of the correctness reward, as in GRPO-Zero and Reasoning Gym); if partial credit is added, make it unreachable without progress on the task (e.g. only for expressions that use the right numbers) and run it as an ablation against binary rather than as the default.
- A cheap diagnostic to log per step: fraction of rollouts with format reward but zero answer reward, mean response length, and fraction hitting `max_gen_len`. Looping-tag and length-farming failures show up in these before accuracy moves.

### Gaps
- No source was found that specifically analyzes the safety of `eval` in RL reward functions or documents an incident from it; the weaknesses listed are my own reading of the code and should be tested.
- No peer-reviewed controlled comparison of binary vs shaped rewards on Countdown at 3B was found; the available evidence is student projects and one blog on GSM8K at 0.5B.

## LoRA vs. full fine-tuning for GRPO: quality, memory, speed, checkpoint size, and from-scratch feasibility

### Takeaway
Published results are mixed but mostly favorable: LoRA matched full fine-tuning reward curves for GRPO on a 3B model in one reproduction and beat full-FT baselines at 1.5B in Tina, while two small-model studies saw vanilla GRPO + LoRA or low-rank adapters fail to improve. Reported guidance is to adapt all linear layers, use a learning rate about 10x the full-FT value, and that low ranks suffice for RL. For a 3B model a rank-16 all-linear adapter is about 30M parameters (about 1%), turning a roughly 6 GB checkpoint into tens of MB.

### Cited Findings
- Thinking Machines "LoRA Without Regret" (Schulman et al., 2025), as summarized by the TRL docs: LoRA can match full fine-tuning when configured correctly while using about 67% of the compute; apply LoRA to all weight matrices (attention-only underperforms even at matched parameter count); RL needs low capacity ("policy gradient algorithms extract roughly ~1 bit of information per episode"), recommended rank 1-32 for RL vs 256 for post-training-scale SFT; optimal LoRA lr is about 10x the full-FT lr and roughly rank-independent; LoRA is less tolerant of large batch sizes (recommended effective batch < 32). — [TRL: LoRA Without Regret](https://huggingface.co/docs/trl/v0.25.0/en/lora_without_regret)
- TRL reproduction with GRPO on SmolLM3-3B, 500 steps on OpenR1-Math-220k: LoRA (r=1, alpha=32, all-linear, lr 1e-5) average train reward curve "matches the full fine-tuning curve" (full FT lr 1e-6), with "significantly less memory" (shown as a figure; no GB number in the text). — [TRL: LoRA Without Regret](https://huggingface.co/docs/trl/v0.25.0/en/lora_without_regret)
- Tina (arXiv 2504.15777): DeepSeek-R1-Distill-Qwen-1.5B + LoRA (rank 32, alpha 128, dropout 0.05) trained with GRPO on two L40S GPUs, about one minute per RL step; best checkpoint cost $9 (training + evaluation), one full epoch $14, all paper experiments $526 at about $1/GPU-hour. Best Tina model averaged 50.60% over six math benchmarks vs 41.60% for its full-FT counterpart (Open-RS2) and 48.74% for DeepScaleR; abstract claims ">20%" gain and "an estimated 260x cost reduction" (derivation not shown in the body). Hypothesis: LoRA quickly learns the output structure/format RL rewards while preserving base knowledge. — [Tina paper](https://arxiv.org/html/2504.15777)
- "Plasticity vs. Rigidity" (arXiv 2601.06677): GRPO + LoRA ranks 8/64/256 on models <= 1.5B, one A40 48GB, 24-hour cutoff, about 300 update steps, about $7.20 per run on vast.ai, max response 3,584 tokens, group size 8. Authors state "Given the 48GB memory constraint, full-parameter fine-tuning was infeasible" (in their verl setup). Qwen2.5-1.5B-Instruct showed no change on AIME/AMC (2.5 -> 2.5, 24.2 -> 24.2) though it improved on MATH500; rank 8 consistently failed; high rank (256) helped the already-reasoning DeepScaleR-1.5B (AIME24 28.9 -> 40.0) but destabilized Qwen2.5-Math-1.5B and Qwen3-0.6B. Single seed, no hyperparameter search. — [arXiv 2601.06677](https://arxiv.org/html/2601.06677v1)
- Lee and Tong (arXiv 2504.20834): Qwen2-1.5B, LoRA on query/value projections of only the last 1/3 or 1/4 of layers (rank 16 or 8), lr 1e-4: vanilla full-token GRPO did not improve over base (SVAMP 45.0 -> 46.7; multiplication 3.9 -> 4.4), while token-subset variants did (up to 71.6 and 70.0). Authors caution against concluding GRPO is broadly inferior. — [arXiv 2504.20834](https://arxiv.org/html/2504.20834v1)
- A December 2025 study reports that structural LoRA variants (notably DoRA) outperform standard LoRA and often surpass full fine-tuning for RL reasoning. [SNIPPET] — [arXiv 2512.23165](https://arxiv.org/html/2512.23165v1)
- Qwen2.5-0.5B GRPO on GSM8K with LoRA r=16, alpha=32 ran on a Colab T4/L4. [STUDENT] — [Binary Beats Tiered blog](https://tripathysagar.github.io/sagaTrip/13_grpo-reward-design.html)
- GRPO-Zero full fine-tuning of the 3B model fits a 48GB A40 by default and a 24GB card only by moving optimizer state to CPU. — [GRPO-Zero README](https://github.com/policy-gradient/GRPO-Zero)

### Inferences
- Adapter size for Qwen2.5-3B [CALC, architecture dimensions UNVERIFIED from memory: 36 layers, hidden 2048, MLP 11008, key/value projection output 256, about 3.09B parameters]: LoRA on all seven linear maps per layer costs r x 51,968 parameters per layer, i.e. r x 1.87M in total. r=8 is about 15.0M, r=16 about 29.9M (about 1.0% of the model), r=32 about 59.9M. A rank-16 adapter checkpoint is about 60 MB in bfloat16 or 120 MB in float32, versus roughly 6.2 GB for full bfloat16 weights, about a 50-100x reduction. Adding Adam moments for full resume: about 180-360 MB for LoRA vs roughly 18.5 GB for full fine-tuning (weights + two moment tensors in bfloat16).
- Training memory [CALC, UNVERIFIED]: full FT holds weights + gradients + two Adam moments, about 4 x 6.2 GB = roughly 25 GB before activations in bfloat16, which is consistent with upstream needing CPU optimizer offload on 24GB. LoRA freezes the base so gradients and optimizer state are under 0.5 GB, leaving about 6.2 GB of weights plus activations. Activation memory for backprop through a 1,024-token sequence is unchanged by LoRA, so `micro_batch_size` is still bounded by activations; the gain is that the 3B model would fit a 24GB L4 without the CPU-offload workaround and with a larger micro-batch.
- Speed: LoRA does not speed up rollout generation (and adds a small cost unless adapters are merged for sampling), and backward still traverses the whole network; the cited 67% compute figure is the best available estimate of the saving. Since generation typically dominates GRPO wall-clock, expect a modest, not dramatic, speedup. [UNVERIFIED]
- From-scratch feasibility: a LoRA linear wrapper (frozen `W`, trainable `A` with small random init, `B` zero init, scale alpha/r, optional merge/unmerge), a function that swaps it into the custom Qwen model's `nn.Linear` layers, a parameter filter for the optimizer, and adapter-only save/load fit comfortably in about 100 lines of PyTorch with no new dependency. No source states a line count; this is my estimate.
- Config implied by the evidence for an ablation: all-linear targets, rank 16-32, lr about 1e-4 (10x upstream's 1e-5), and note that upstream's 256-rollout step is far above the "< 32 effective batch" guidance, so LoRA may be less forgiving of that batch size. Rank 8 and attention-only/partial-layer placements are the configurations with documented failures.
- A LoRA-vs-full comparison on Countdown at 3B in a dependency-free code base appears to be unpublished (none found), which makes it a credible differentiating experiment.

### Gaps
- No measured GPU-memory figure (GB) for LoRA vs full FT GRPO at 3B was found; the TRL page shows it only as an image.
- No published LoRA-vs-full GRPO comparison on Countdown specifically was found.
- The original Thinking Machines post was read only through the TRL summary.
- Qwen2.5-3B layer dimensions and parameter count should be checked against the model's `config.json` before quoting adapter sizes.

## What does robust Spot/preemptible training need, and what are Spot discounts and interruption rates for g6e/g6/g5 in 2026?

### Takeaway
AWS gives a best-effort two-minute warning through instance metadata and EventBridge and recommends polling every 5 seconds; a job survives only if it can checkpoint full training state within that window or already checkpoints periodically to durable storage. Third-party trackers put g6e.xlarge Spot in us-east-1 at roughly $0.87-0.96/hr against $1.861 on-demand (about 50% off) with interruption frequency in the worst (>20%) band, but trackers disagree and none is an AWS primary source.

### Cited Findings
- A Spot interruption notice is issued two minutes before EC2 stops or terminates the instance (hibernation begins immediately, without the two-minute lead). Notices are "emitted on a best effort basis". AWS recommends checking every 5 seconds. — [AWS EC2 User Guide: Spot interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)
- Detection: IMDSv2 token via `PUT http://169.254.169.254/latest/api/token`, then `GET http://169.254.169.254/latest/meta-data/spot/instance-action`, which returns e.g. `{"action": "terminate", "time": "2017-09-18T08:22:00Z"}` or HTTP 404 when no interruption is pending. `spot/termination-time` is kept only for backward compatibility. The same notice is available as the EventBridge event "EC2 Spot Instance Interruption Warning". Possible actions: hibernate, stop, terminate. — [AWS EC2 User Guide: Spot interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)
- g6e.xlarge on-demand in us-east-1: $1.8610/hr (page updated 16 Jul 2026). Spot in us-east-1: cheapest AZ $0.9206/hr, 24-hour min/avg/max $0.9083 / $0.9582 / $1.0505; interruption rate band ">20%". [SNIPPET] — [Holori g6e.xlarge](https://calculator.holori.com/aws/ec2/g6e.xlarge/us-east-1)
- DoiT lists g6e.xlarge us-east-1 Spot at about $0.8667/hr (cheapest AZ us-east-1b), disruption ">20%", available in four AZs. [SNIPPET] — [DoiT g6e.xlarge spot](https://compute.doit.com/spot/us-east-1/g6e.xlarge)
- Conflicting tracker: devzero lists us-east-1 Spot at $1.833 vs on-demand $1.861 (about 1.5% off). [SNIPPET] — [devzero g6e.xlarge](https://www.devzero.io/instances/aws/g6e.xlarge); contradicted by [Holori](https://calculator.holori.com/aws/ec2/g6e.xlarge/us-east-1) and [DoiT](https://compute.doit.com/spot/us-east-1/g6e.xlarge)
- Interruption bands vary by size within the family: g6e.8xlarge is shown at 10-15%. [SNIPPET] — [Holori g6e.8xlarge](https://calculator.holori.com/aws/ec2/g6e.8xlarge)
- Upstream GRPO-Zero saves checkpoints every 100 steps (`ckpt_save_interval: 100`) into `ckpt_dir`; the task brief states only model weights are saved. — [GRPO-Zero config.yaml](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/config.yaml)

### Inferences
- Budget arithmetic [CALC]: at $1.861/hr on-demand, $50 buys 26.9 h and $150 buys 80.6 h of g6e.xlarge. At about $0.92/hr Spot, $50 buys about 54 h and $150 about 163 h. At the brief's $1.32/hr for g6.4xlarge, $50 buys 37.9 h. Spot roughly doubles the number of runs if interruptions are handled.
- The ">20%" band is, by AWS Spot Advisor convention, the share of instances interrupted over the trailing month, not per hour [UNVERIFIED]; for runs of a few hours most will finish, but a multi-run campaign should expect several interruptions.
- Minimum state for exact resume in this code base: model weights (or LoRA weights), optimizer state (Adam moments and step count), global step, Python/NumPy/torch CPU and CUDA RNG states, the dataset sampling position or the data-order seed, config hash, and metric/log offsets. Without optimizer state, Adam restarts with zero moments and bias correction, which perturbs the first steps after resume; without RNG and data position the run is not reproducible and may re-sample the same questions.
- Two-minute feasibility [CALC, UNVERIFIED throughput]: a full-FT resume checkpoint for the 3B model is roughly 18.5 GB in bfloat16 (weights + two moments); writing that to EBS gp3 at default 125 MB/s takes about 2.5 minutes, longer than the notice, and uploading to S3 adds more. So for full FT the safe design is periodic checkpointing (e.g. every 25-50 steps) with background `aws s3 sync`, using the notice only to stop cleanly. With LoRA the resume state is a few hundred MB and can be written and uploaded inside the two-minute window, which is a concrete synergy between the two features.
- Robustness details worth implementing: write to a temp file then atomic rename; keep the last two checkpoints; upload a small `latest.json` pointer last; poll the metadata endpoint from a background thread and also handle SIGTERM; at startup, auto-resume from the newest complete checkpoint in S3; choose "stop" or use a persistent Spot request so the instance relaunches; do not rely on the root EBS volume surviving a terminate.
- A step of 256 rollouts is the natural atomic unit: abandoning a partially generated step on interruption loses at most one step of work.

### Gaps
- No AWS primary-source figure (Spot Instance Advisor or price history) was retrieved for g6e/g6/g5 in December 2026; all price and interruption numbers are third-party trackers of uncertain date, and they disagree by up to 2x on Spot price. Check the Spot Instance Advisor and `describe-spot-price-history` on the day.
- No Spot price or interruption data was collected for g6.4xlarge (L4) or g5 (A10G) instances.
- Whether a new AWS account can obtain G-family Spot or on-demand vCPU quota without a limit increase (a common blocker for students) was not researched.
- S3 and EBS costs for checkpoints were not priced.
- No measured checkpoint write/upload timing for this model size was found.

## Would a smaller model (Qwen2.5-0.5B or 1.5B-Instruct) let many ablation runs fit the budget? Published GRPO results at those sizes

### Takeaway
Smaller models are much cheaper per step but the evidence on whether they learn Countdown from RL alone is negative to mixed: TinyZero states 0.5B fails, course projects reach about 50-70% only with SFT warm starts, and no reliable 1.5B Countdown number or wall-clock time was found. The 1.5B model is the plausible ablation size, but that is an inference, not a published result.

### Cited Findings
- TinyZero: "For Qwen2.5-0.5B base, we know it fails to learn reasoning"; the 3B base model develops "self-verification and search abilities". — [TinyZero README](https://github.com/Jiayi-Pan/TinyZero)
- CS224R projects with Qwen2.5-0.5B on Countdown: about 50% pass@1 (ceiling 52.75%) in one; pass@1 0.680 in another; 0.716 for a modified GRPO; one ran 250 gradient steps on a single H100 via Modal. Wall-clock times not reported in the snippets. [SNIPPET][STUDENT] — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Timothy%20Yu%20Yash%20Ranjith%20submission_416252642/CS224R_Final_Paper.pdf)
- A Microsoft tech-community post reproducing the "aha moment" says Qwen 0.5B occasionally showed it after about 300 samples and Qwen 1.5B after about 100 samples. [SNIPPET] — [Microsoft blog](https://techcommunity.microsoft.com/blog/azure-ai-services-blog/-/4381657)
- Qwen2.5-0.5B on GSM8K with SFT + LoRA GRPO: 24.39% -> 49.70% after 1,000 steps on a Colab T4/L4; without the SFT warm start a short run reached only 27.73%. [STUDENT] — [Binary Beats Tiered blog](https://tripathysagar.github.io/sagaTrip/13_grpo-reward-design.html)
- Qwen2.5-1.5B-Instruct with LoRA GRPO for about 300 steps / 24 h on an A40 ($7.20): improved on MATH500, no change on AIME24/25 or AMC23. — [arXiv 2601.06677](https://arxiv.org/html/2601.06677v1)
- Qwen2-1.5B with LoRA: vanilla GRPO gave no gain on SVAMP or 3x3-digit multiplication; modified token-level methods reached about 70%. — [arXiv 2504.20834](https://arxiv.org/html/2504.20834v1)
- 3B reference points: about 50% Countdown at step 450 after about 6 h on 4x H100 (Mini-R1); about 60% (nano-aha-moment); "a few hours" on one A40 at $0.44/hr on RunPod (GRPO-Zero, no accuracy stated). — [Mini-R1 blog](https://huggingface.co/blog/open-r1/mini-r1-contdown-game); [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment); [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)

### Inferences
- Cost scaling [CALC, UNVERIFIED]: forward/backward cost is roughly proportional to parameter count for fixed tokens, so 1.5B is about 2x and 0.5B about 6x cheaper per step than 3B, before any batching gains from the freed memory. If a 3B run takes about 4-6 h on an L40S (about $7.50-11 on-demand, about $4-6 on Spot), a 1.5B run would be about $2-5, allowing on the order of 10-30 ablation runs inside $50-150 versus about 5-15 at 3B.
- Risk: at 0.5B, pure RL from the instruct checkpoint may show little or no learning on Countdown (TinyZero), so an ablation grid at 0.5B could return all-flat curves. A sensible plan is one early pilot at 1.5B (a few hundred steps) to confirm a non-flat learning curve before committing the grid, with final headline runs at 3B.
- Easier tasks (lower difficulty settings in a procedural generator, or 3-number-only Countdown) are another way to make small models learn within budget.
- The custom Qwen2.5 implementation should load 0.5B/1.5B with only config changes since the family shares an architecture. [UNVERIFIED]

### Gaps
- No published Countdown accuracy for Qwen2.5-1.5B-Instruct under GRPO was found.
- No measured single-GPU wall-clock time to a stated Countdown accuracy was found for any model size; all timing claims are vague ("a few hours") or multi-GPU.
- TinyZero's 0.5B statement is about the base (non-instruct) model; whether 0.5B-Instruct behaves the same is not established.
- The Microsoft post's numbers come from a search summary and are qualitative.

## Other throughput levers: rollout batching, early stopping of finished sequences, torch.compile, gradient checkpointing cost, bfloat16 vs float32 master weights

### Takeaway
Very little measured evidence was found for these levers in a from-scratch GRPO setting; the confirmed facts are upstream's own settings (256 rollouts, micro-batch 2, bfloat16, optional CPU-side optimizer) and reference batch sizes from nano-aha-moment. Most of what follows is engineering inference that should be validated with a short profiling run before any claim is made.

### Cited Findings
- Upstream runs the model in `bfloat16`, generates 256 rollouts per step, and backpropagates with `micro_batch_size: 2` (gradient accumulation), with an optional `memory_efficient_adamw` that moves optimizer state to CPU for 24GB cards "with a small overhead". — [GRPO-Zero config.yaml](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/config.yaml); [GRPO-Zero README](https://github.com/policy-gradient/GRPO-Zero)
- Upstream has an optional overlong-episode filter (`skip_unfinished_episodes`), disabled by default. — [GRPO-Zero README](https://github.com/policy-gradient/GRPO-Zero)
- nano-aha-moment per-device batch sizes for a 3B model on 80GB A100s: 32 at 1,024 tokens, 16 at 2,048, 8 at 4K; optional flash-attention build. — [nano-aha-moment README](https://github.com/McGill-NLP/nano-aha-moment)
- TinyZero suggests enabling gradient checkpointing when running out of VRAM. — [TinyZero README](https://github.com/Jiayi-Pan/TinyZero)
- With vLLM generation on 4x H100, a 3B GRPO step with 8 generations per sample takes 45-60 s; Tina's LoRA steps on two L40S take about one minute. — [Mini-R1 blog](https://huggingface.co/blog/open-r1/mini-r1-contdown-game); [Tina paper](https://arxiv.org/html/2504.15777)
- Lee and Tong trained in float32 on a 40GB A100 partition and note gradient accumulation trades wall-clock for memory. — [arXiv 2504.20834](https://arxiv.org/html/2504.20834v1)
- TRL's GRPO example sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation. — [TRL: LoRA Without Regret](https://huggingface.co/docs/trl/v0.25.0/en/lora_without_regret)

### Inferences
All items below are [UNVERIFIED] engineering reasoning.
- Early stopping of finished sequences: in batched sampling, rows that emitted EOS still cost a forward pass each step unless removed. Countdown answers are typically far shorter than the 1,024-token cap, so compacting the batch and KV cache as rows finish (or at intervals) and stopping when all are done can cut generation compute substantially; the saving equals 1 minus (mean length / max length in the batch). Logging the length distribution quantifies it first.
- Rollout batching: with KV cache, generation memory is small relative to training memory, so all 256 rollouts can likely be sampled in one or two batches on 48GB; sorting or bucketing by prompt length reduces padding. Sharing the prompt's KV cache across the 8 answers of the same question avoids recomputing the prompt 8 times, though prompts here are short (<= 256 tokens) so the gain is modest.
- Training-side batching: `micro_batch_size: 2` means 128 backward passes per step; padding to the longest of 2 sequences is cheap, but bucketing episodes by length and using a token-budget micro-batch (more short episodes per pass) would raise GPU utilization. With LoRA freeing about 18 GB of gradient and optimizer memory, the micro-batch can grow.
- torch.compile: helps steady-shape forward/backward (training pass) more than token-by-token generation with changing shapes, where recompilation and dynamic-shape guards can erase gains; compile time of minutes is a real cost on short Spot runs. Worth an A/B on the training pass only.
- Gradient checkpointing: trades roughly one extra forward pass (commonly quoted as about 20-30% slower backward phase) for much lower activation memory; with micro-batch 2 on 48GB it is probably unnecessary, but it is the lever that lets full FT of 3B fit 24GB alongside CPU optimizer offload.
- bfloat16 master weights: upstream keeps the weights themselves in bfloat16 with lr 1e-5. bfloat16 has about 8 bits of mantissa, so an update smaller than roughly 1/256 of a weight's magnitude can round away entirely; Adam's per-parameter step is about lr = 1e-5, which is below that threshold for weights larger than about 2.6e-3 in magnitude [CALC]. This suggests many updates are lost or stochastic in effect. Float32 master weights with bfloat16 autocast is the standard remedy but doubles weight and optimizer memory for full FT (about 12.4 GB weights, about 25 GB Adam moments), which does not fit comfortably on 48GB with activations. LoRA sidesteps this: keep the frozen base in bfloat16 and the small adapters and their optimizer state in float32 at negligible memory cost. This is a testable hypothesis and a possible differentiating ablation, not an established result.
- Evaluation cost: upstream evaluates 128 test items every 10 steps; with greedy decoding and early stopping this is small, but evaluating less often or on a fixed 64-item subset saves time on a tight budget; note 128 items gives a standard error of about 4.4 percentage points at 50% accuracy [CALC], so small differences between ablations are not resolvable without more eval items or multiple seeds.

### Gaps
- No measured numbers were found for torch.compile speedup, gradient-checkpointing slowdown, or early-stop savings in a from-scratch GRPO loop on L40S/L4.
- No source was found that tests bfloat16 master weights vs float32 for RL fine-tuning; the precision argument above is arithmetic, not an observed result.
- No L4 (24GB) throughput figures for a 3B model were found; whether the L4 at $1.32/hr is cost-effective against the L40S at $1.86/hr depends on a throughput ratio that was not measured (the L40S is generally several times faster, which would make it cheaper per step [UNVERIFIED]).
- Per-step wall-clock for upstream GRPO-Zero on an A40/L40S (generation vs backward split) is not published; a 10-step profile is needed to prioritize any of these levers.

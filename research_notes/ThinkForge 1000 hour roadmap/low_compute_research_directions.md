# Ambitious but compute-light research directions in RL for LLM reasoning (state as of 13 Dec 2026)

Verification labels used on every finding:

- **[FULL]** = the paper's full HTML text was fetched this session and summarised by a fetch tool (numbers come from the body text, but through a summarising model, so re-check before quoting in a paper).
- **[ABS]** = only the arXiv abstract page was fetched this session. Models, compute and numbers not in the abstract are unknown.
- **[SNIP]** = only a search-result snippet was seen. Treat as a lead, not a fact.
- **[MEM]** = from the researcher's background knowledge, NOT checked this session. Unverified; arXiv IDs with this label must be confirmed before use.

Excluded on purpose (covered by the earlier round): GRPO variants (DAPO, Dr. GRPO, GSPO, LGPO, std-normalisation, LoRA vs full FT, group size) and Reasoning Gym as a task menu. Some replay papers (2606.04560, 2606.01281) already appear in the earlier notes and are only named here.

Scope note: about 30 tool calls were used. Several abstracts did not state model names or compute; those are listed as gaps rather than guessed.

---

## 1. Mechanistic interpretability of RL fine-tuning: what does GRPO change inside the model, and is "Qwen2.5 on Countdown" already studied?

### Takeaway
By late 2026 there is a real but small literature (about six papers) on what RL changes inside small Qwen-class models, and it mostly says "RL re-weights existing features and formatting scaffolds in late layers, it does not build new machinery". None of the papers found does an internal (weights / heads / SAE) analysis of a Qwen2.5 model trained with GRPO on Countdown; the one Countdown RL paper found (2512.01775) is behavioural as far as its abstract shows. This is the most open and cheapest-to-run direction, because all analysis happens after training on saved checkpoints.

### Cited Findings

**What RL changes (SAE / feature level)**
- "What Does an LLM Learn from Reinforcement Learning? A Mechanistic Interpretability Perspective with Fixed-SAE Track" (arXiv 2609.15064, 14 Sep 2026; Du, Tang, Duan, Liu). Method: one shared SAE per layer trained on activations pooled over the base model and all RL checkpoints, so feature directions are fixed and drift can be measured. Abstract claims drift is "small, gradual, concept specific", concentrated in late layers; RL mainly raises sampling of "ladder tokens" and formatting scaffolds (step breaks, answer delimiters); steering those features into the base model recovers "around 80%" of the RL gain; conclusion: RL "primarily elicits capabilities the model already possesses". [ABS] — [arXiv abs](https://arxiv.org/abs/2609.15064)
- Same paper, body details: primary model Qwen2.5-1.5B-Instruct (28 layers, hidden 1536); also Qwen2.5-3B, Qwen2.5-7B (LoRA), Qwen2.5-Math-1.5B. Algorithms: GRPO, REINFORCE, RLOO. Training data MATH-hard and GSM8K+MATH; eval GSM8K, MATH-500, MMLU, BBH logical deduction, ARC-Challenge. 13 checkpoints (steps 0-600, every 50). Main SAE at layer 27 of the 1.5B model (layer 34 for 3B); depth study at layers 6, 13, 20, 24, 27. SAE is TopK, k=32, expansion 8, 12,288 features. Countdown is not used. Compute/GPU hours not reported. No code URL found in the text. [FULL] — [arXiv HTML](https://arxiv.org/html/2609.15064v1)
- Same paper, caveats: causal ablations are clean at 1.5B but inconclusive at 3B and 7B; the "reasoning feature set" cannot be injected as a static direction. The fetch tool also flagged that the body's steering numbers (steered strict accuracy 0.192 vs RL-final 0.175) do not obviously match the abstract's "around 80%" figure. Treat the 80% number as unverified until the PDF is read directly. [FULL, with noted inconsistency] — [arXiv HTML](https://arxiv.org/html/2609.15064v1)
- A search summary of the same cluster of papers stated that GRPO-trained models "strongly increase strict accuracy and tag-rate on both GSM8K and MATH-500, whereas lenient accuracy changes only modestly", i.e. a large share of measured gain may be answer formatting. Which paper this sentence belongs to was not confirmed. [SNIP] — [search hit: arXiv 2609.15064](https://arxiv.org/pdf/2609.15064)
- "Reasoning or Pattern Exploitation? Mechanistic Insights from RL-Trained Language Models" (arXiv 2610.39182, 29 Oct 2026; Nagar, Tan). GRPO on "small-scale LLMs" playing Tic-Tac-Toe (finite, exhaustively analysable), SAEs plus causal interventions. Claims: RL "neither adds nor removes concept information but reorganizes which features dominate the representation"; models lean more on information explicit in the prompt (turn, occupancy); symmetries and forks are "weakly represented"; the decision is located in "the late-layer state". Exact models, numbers and compute are not in the abstract. [ABS] — [arXiv abs](https://arxiv.org/abs/2610.39182)

**Steering vectors as a compressed description of RL**
- "Small Vectors, Big Effects: A Mechanistic Study of RL-Induced Reasoning via Steering Vectors" (arXiv 2509.06608, v1 8 Sep 2025, v4 2 Feb 2026; Sinii et al.). Per-layer steering vectors are added to the residual stream of a frozen base model and trained with an RL objective. They "explain a large portion of full fine-tuning performance increase". The last-layer vector acts as a token-substitution bias on the first generated token (boosting tokens like "To", "Step"); the penultimate-layer vector works through the MLP and unembedding, up-weighting process words; vectors transfer to other models in the same family. Models, tasks, exact recovery percentage and compute are not in the abstract. [ABS] — [arXiv abs](https://arxiv.org/abs/2509.06608)
- "Understanding Reasoning in Thinking Language Models via Steering Vectors" (arXiv 2506.18167; Venhoff, Arcuschin, Torr, Conmy, Nanda; ICLR 2025 workshop). Extracts steering vectors for backtracking and uncertainty in DeepSeek-R1-Distill models; evaluated on 500+ tasks in 10 categories. [SNIP] — [arXiv HTML](https://arxiv.org/html/2506.18167v1)
- "Reasoning-Finetuning Repurposes Latent Representations in Base Models" (arXiv 2507.12638). A direction in base Llama-3.1-8B's residual stream induces backtracking when used to steer the reasoning-finetuned model, but neither base-derived nor reasoning-derived vectors induce backtracking in the base model. [SNIP] — [arXiv HTML](https://arxiv.org/html/2507.12638v1)

**Model diffing**
- "Base Models Know How to Reason, Thinking Models Learn When" (arXiv 2510.07364, v1 8 Oct 2025, v4 7 Jul 2026; Venhoff, Arcuschin, Torr, Conmy, Nanda; ICML 2026 Spotlight per the arXiv page). Nine base/thinking pairs (4 RL-trained, 4 SFT-distilled, 1 mixed). "Constructive model diffing": rebuild the base-to-finetuned difference from category steering vectors (mechanisms) plus a classifier for when each fires (heuristics). Hybrid models recover "roughly 76% of the RL base-to-thinking gap but only 11% of the SFT gap". Model names and compute not on the abstract page. [ABS] — [arXiv abs](https://arxiv.org/abs/2510.07364)

**Weight-level diffs**
- "Reinforcement Learning Finetunes Small Subnetworks in Large Language Models" (arXiv 2505.11711, 16 May 2025, v2 18 Dec 2025; Mukherjee, Yuan, Hakkani-Tur, Peng; NeurIPS 2025). Across 10 LLMs and 7 RL algorithms, RL updates "just 5 percent to 30 percent of the parameters"; the sparsity is not layer-specific ("nearly all parameter matrices receive similarly sparse updates"); updates are "nearly full-rank"; fine-tuning only that subnetwork "recovers the test accuracy"; subnetworks overlap across seeds, data and algorithms more than chance. [ABS] — [arXiv abs](https://arxiv.org/abs/2505.11711)
- "Towards Understanding Self-play for LLM Reasoning" (arXiv 2510.27072) reports update sparsity for self-play: "AZR-Coder-7B reaches about 45.7% sparsity", placed between RLVR (sparser) and SFT (denser). [FULL] — [arXiv HTML](https://arxiv.org/html/2510.27072v1)
- "GRPO Training Dynamics for Small Language Models" (arXiv 2609.39321, 30 Sep 2026; Ghosh et al.). 1.5B-7B models, several families; studies "tensor-level update dynamics" and whether choice of LoRA target modules/layers helps; "single-node 8xA100 compute budget"; GRPO models beat base "on approximately 80% of mathematical benchmark evaluations" but show "limited capability on MCQ and code reasoning tasks". [ABS] — [arXiv abs](https://arxiv.org/abs/2609.39321)

**Behaviour-level work on Countdown**
- "Cognitive Behaviors that Enable Self-Improving Reasoners" (arXiv 2503.01307; COLM 2025 per the search summary). Uses Countdown to study verification, backtracking, subgoal setting, backward chaining. Qwen shows these naturally (esp. verification, backtracking), Llama lacks them; priming Llama with synthetic examples lets RL amplify backtracking and verification while suppressing the others. [SNIP] — [arXiv PDF](https://arxiv.org/pdf/2503.01307)
- "How Does RL Post-training Induce Skill Composition? A Case Study on Countdown" (arXiv 2512.01775, 1 Dec 2025, v2 22 Oct 2026; Park, Kaur, Arora). Parses solutions as expression trees; reports OOD generalisation "to larger n and to unseen tree shapes", shallow balanced trees learned before deep unbalanced ones, "persistent fragility on right-heavy structures". The abstract describes behavioural analysis only; no mention of weights, heads or probes. Model and compute not in the abstract (this paper is also in the earlier notes). [ABS] — [arXiv abs](https://arxiv.org/abs/2512.01775)

### Inferences
- **Novelty check.** The closest existing work is 2609.15064 (same Qwen2.5 family, GRPO, SAE tracking) but on GSM8K/MATH, and 2512.01775 (Countdown, RL) but behavioural. No paper found combines them. "Mechanistic diff of Qwen2.5-3B before/after GRPO on Countdown, with a programmatic ground truth for every intermediate step" appears unclaimed as of this search. This is an inference from absence in about ten searches, not proof.
- **Why Countdown is a better interp testbed than GSM8K.** Every step of a Countdown solution is machine-checkable (operand, operator, running value, distance to target), so features can be labelled automatically. 2609.15064 found gains were largely formatting on math word problems; on Countdown a solo study can separate "format learned" from "search learned" exactly by scoring strict vs lenient parses and by tree shape (2512.01775's taxonomy).
- **Analyses that need no training GPU spend** (all run on saved checkpoints; a 3B model in bf16 fits on a free-tier 16 GB T4, and the 0.5B/1.5B variants run on CPU slowly):
  1. Weight diff: per-matrix relative norm of (theta_RL - theta_base), update sparsity at a tolerance, effective rank by SVD. Direct replication target: the 5-30% and "nearly full-rank" claims of 2505.11711 at 3B on Countdown.
  2. Subnetwork test: mask updates to the top-k% changed weights and re-evaluate (inference only).
  3. Layer-swap / activation patching between base and RL model to locate which layers carry the gain (Nanda's "low-tech" list, see section 8).
  4. Per-token KL between base and RL model on the same rollouts: where in the think block do they diverge (first token? operator choice? the verification line?).
  5. Train-a-steering-vector replication of 2509.06608 inside the existing GRPO loop: freeze the model, learn one vector per layer. This costs less than a normal GRPO run because only d_model x n_layers parameters get gradients.
  6. Linear probes for "current running value", "target reachable from here", "this step is wrong" on residual activations, base vs RL.
  7. A small TopK SAE (k=32, 8x expansion, as in 2609.15064) on one late layer, pooled over checkpoints. Activations for a few million tokens of Countdown rollouts are cheap to cache.
- Because ThinkForge has a hand-written model, hooks for 3-7 are a few lines; no TransformerLens/nnsight port is required. That is an inference from the codebase description, not something tested here.
- A credible solo claim would be of the form: "On Countdown, X% of the GRPO gain is reproduced by a rank-1 intervention at layers L1-L2; the remaining gain correlates with a verification feature whose activation predicts self-correction", with seeds and confidence intervals.

### Gaps
- Exact models, layer results and compute for 2610.39182 and 2509.06608 were not retrieved (abstract only).
- Whether 2512.01775's full text contains any internal analysis was not checked; only the abstract was read.
- No crosscoder paper applied specifically to an RL-trained small reasoning model was found. Background: crosscoder model diffing (Anthropic, late 2024) and a 2025 paper on crosscoder artefacts in chat-tuning diffs (possibly arXiv 2504.02922) are known to the researcher but were not verified this session. [MEM]
- No source was found reporting attention-head-level changes from GRPO on arithmetic search tasks.
- TransformerLens / SAELens / nnsight documentation was not consulted; support for Qwen2.5 in those libraries as of Dec 2026 is unverified.

---

## 2. Self-play, procedurally generated tasks and automatic curricula

### Takeaway
Absolute Zero Reasoner (AZR) has several 2026 successors, but published self-play results start at 3B coder models and the mechanism studies report entropy collapse and proposer collapse as the central unsolved problems. A Countdown-style domain where the generator and verifier are exact and free is a clean place to study those failure modes at tiny cost.

### Cited Findings
- "Absolute Zero: Reinforced Self-play Reasoning with Zero Data" (arXiv 2505.03335, May 2025, revised Oct 2025; NeurIPS 2025 poster). A single model proposes and solves code-reasoning tasks validated by a code executor. [SNIP] — [arXiv abs](https://arxiv.org/abs/2505.03335), [NeurIPS page](https://neurips.cc/virtual/2025/poster/116121)
- "Towards Understanding Self-play for LLM Reasoning" (arXiv 2510.27072, 31 Oct 2025; Chae, Alam, Rastogi; Math-AI workshop). Models: Qwen2.5-Coder-3B and 7B only, "computational constraints" cited. Findings: self-play improves pass@k at small k but the base model is better at large k (drop not statistically significant); entropy collapse occurs, proposer entropy stays above solver entropy; a frozen-proposer variant keeps higher entropy; rewarding the proposer for a 50% solve rate "had little effect on entropy and reduced final validation accuracy by 2%". Open directions named by the authors: automatic curriculum design, whether self-play's sparsity helps or hurts forgetting, preventing entropy collapse via proposer changes or entropy regularisation. GPU hours not reported. [FULL] — [arXiv HTML](https://arxiv.org/html/2510.27072v1)
- EvoEnv (arXiv 2605.14392, May 2026, Tencent HY per snippet): single-policy proposer-solver with staged validation, solver-relative difficulty calibration, novelty control and pool rotation. [SNIP] — [arXiv HTML](https://arxiv.org/html/2605.14392)
- ANCORA (arXiv 2604.27644, April 2026 per snippet): unified proposer/solver policy; reports that "sparse verifier feedback otherwise drives Proposer collapse", needing stabilisers. [SNIP] — [arXiv PDF](https://arxiv.org/pdf/2604.27644)
- R-Zero (arXiv 2508.05004, 2025): Challenger and Solver from one base model; solver trains on filtered questions with self-voted pseudo-labels (no external verifier). [SNIP] — [arXiv HTML](https://arxiv.org/html/2508.05004v2)
- "The Chase Is the Curriculum..." pursuit-evasion self-play (arXiv 2608.21871): notes that in proposer-style methods learnability is enforced only post hoc. [SNIP] — [arXiv PDF](https://arxiv.org/pdf/2608.21871)
- A Stanford CS224R student report on two-policy self-play with an information-gain proposer found the learned curriculum underperformed a fixed dataset because of proposer entropy collapse; diversity regularisation plus mixing curated data made it competitive. Course project, not peer reviewed. [SNIP] — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Finn%20Staeblein%20submission_416286016/CS244r_final_report-2.pdf)
- Reasoning Gym paper (arXiv 2505.24760): adaptive-difficulty curriculum RLVR beat fixed-difficulty training. (Task suite itself is covered in earlier notes; cited only for the curriculum result.) [SNIP] — [arXiv HTML](https://arxiv.org/html/2505.24760v2)
- Difficulty-targeted selection: DOTS (arXiv 2506.05316) prefers questions with predicted solve rate near 0.5, see section 3. [FULL] — [arXiv HTML](https://arxiv.org/html/2506.05316v1)
- "Prompt Replay" (arXiv 2603.21177): re-inserts medium-difficulty prompts into a buffer, mixed with fresh ones, keeping training on-policy. [SNIP] — [arXiv PDF](https://arxiv.org/pdf/2603.21177)

### Inferences
- Smallest published self-play scale found: 3B (Qwen2.5-Coder-3B in 2510.27072). No sub-3B self-play result was found. A working 0.5B-3B proposer-solver on Countdown would be at or below the smallest published scale.
- Countdown removes the expensive part of AZR (sandboxed code execution, validity filtering): a proposed puzzle is a list of numbers and a target, validity and solvability are decided by brute-force search in microseconds, and exact difficulty (number of solutions, minimum tree depth) is known. This allows measuring proposer collapse against ground truth, which the papers above could not do.
- Solo experiment ladder: (a) fixed uniform sampling; (b) scripted adaptive curriculum that targets a 50% solve rate per difficulty bucket (teacher is a bandit, no extra model); (c) learned proposer sharing weights with the solver. Measure solver accuracy per unit of generated tokens, proposer entropy, and coverage of the true puzzle space. The 2510.27072 finding that a 50%-solve-rate proposer reward did not help is a specific claim to test.
- Step (b) costs nothing beyond normal training. Step (c) roughly doubles token generation per step.

### Gaps
- Compute for AZR, EvoEnv, ANCORA and R-Zero was not retrieved. AZR's original experiments used 7B and 14B coder models according to the researcher's memory. [MEM]
- "SOAR" (bilevel teacher-student meta-RL) was named in a search summary without ID or details; unverified.
- No published teacher-student curriculum result specifically at 0.5B-1.5B was found.

---

## 3. Sample and compute efficiency of RL for reasoning

### Takeaway
Rollout replay and difficulty-targeted question selection have measured savings of roughly 25-65% wall-clock at 1.5B-7B, but every result found used 8-GPU nodes and math word problems; none reports savings on a single 24 GB GPU or on a procedurally generated task. Early termination of hopeless rollouts, which is exactly computable on Countdown, was not found in any paper.

### Cited Findings
- DOTS + Rollout Replay: "Improving Data Efficiency for LLM Reinforcement Fine-tuning Through Difficulty-targeted Online Data Selection and Rollout Replay" (arXiv 2506.05316, 5 Jun 2025; Sun et al., UIUC/NYU/UT Austin/Microsoft). Models Qwen2.5-Math-1.5B, Qwen2.5-3B, Qwen2.5-Math-7B. Replay: FIFO buffer, 50% fresh rollouts per batch, capacity 256 or 512, importance-sampling-corrected GRPO loss. Total training time reduced 24.94% to 64.60% (mean 38.8% over six settings); for Qwen2.5-3B: 35.10% (DeepScaleR) and 64.60% (DeepMath). Replay alone cut about 20% on 1.5B without hurting accuracy. Difficulty predictor Pearson r 0.70-0.78 with true difficulty. Hardware: 8x L40S (1.5B, 3B), 8x A100 (7B). All runs 60 steps. Authors suggest prioritised replay as future work. Abstract says "66 LLM-dataset combinations" while the body describes six; unresolved inconsistency (possibly a typo). [FULL] — [arXiv HTML](https://arxiv.org/html/2506.05316v1)
- RePO (arXiv 2506.09340): per-prompt buffer of past outputs with off-policy updates; reported "15% compute increase for 48% more effective optimization steps on Qwen3-1.7B". [SNIP] — [arXiv HTML](https://arxiv.org/html/2506.09340v1)
- ExGRPO (arXiv 2510.02245): replay of partially correct trajectories, selected strategically. [SNIP] — [arXiv PDF](https://arxiv.org/pdf/2510.02245v2)
- BAPO "Buffer Matters" (arXiv 2602.20722, ICLR 2026 per snippet): off-policy RLVR with difficulty-aware replay that re-evaluates historically hard samples. [SNIP] — [arXiv PDF](https://arxiv.org/pdf/2602.20722v2)
- DyJR (arXiv 2603.16157): dynamic-capacity buffer aimed at the memory cost of full-history replay such as RLEP. [SNIP] — [arXiv HTML](https://arxiv.org/html/2603.16157v1)
- Advantage-prioritised rollout replay (arXiv 2606.04560) and POPO (arXiv 2606.01281) are already in the earlier notes. [SNIP] — [arXiv PDF](https://arxiv.org/pdf/2606.04560), [arXiv HTML](https://arxiv.org/html/2606.01281v1)
- SFT-then-RL: "Outcome Rewards Do Not Guarantee Verifiable or Causally Important Reasoning" (arXiv 2604.22074) reports SFT on 512 expert traces before RLVR raises sufficiency-of-reasoning from about 0.2 or lower to about 0.75. [FULL] — [arXiv HTML](https://arxiv.org/html/2604.22074)
- Warm start by distillation from a toy domain: "Warm Up Before You Train" (arXiv 2505.13718, 19 May 2025, v3 30 Jan 2026; EMNLP 2025; Shrestha et al.). Stage 1 distils long CoTs from Knights-and-Knaves puzzles; stage 2 RLVR with 100 or fewer target examples; warmed-up model "consistently outperforms" base under the same RLVR data and keeps cross-domain generalisation better. Model sizes and numbers not on the abstract page. [ABS] — [arXiv abs](https://arxiv.org/abs/2505.13718)
- Low-data small-model study (arXiv 2604.18381 or 2604.18574; the search summary did not say which): training on mixed-complexity data "is associated with up to 5x the sample efficiency", and easy-task training generalises to harder ones. [SNIP, ID ambiguous] — [arXiv HTML](https://arxiv.org/html/2604.18381)
- Cost anchor for small-model RL: "Reinforcement Learning for Reasoning in Small LLMs: What Works and What Doesn't" (arXiv 2503.16219, v2 20 Jan 2026; Dang, Ngo). DeepSeek-R1-Distill-Qwen-1.5B, GRPO, 4x A40 48 GB for 24 h, about $42; 7,000 samples; AMC23 63% to 80% at 50 steps; AIME24 46.7% (authors compare to o1-preview 44.6%); degradation after 150-200 steps (KL instability, language drift, length-cap truncation). Estimated costs of comparators: DeepScaleR-1.5B-Preview $3,629, Qwen2.5-7B-SimpleRL $1,633. Single runs with hand-picked checkpoints. [FULL] — [arXiv HTML](https://arxiv.org/html/2503.16219v2)

### Inferences
- Smallest scale with measured efficiency savings: 1.5B (2506.05316) and 1.7B (2506.09340). Compute: 8-GPU nodes. Nothing found below that, and nothing on single-GPU budgets.
- Solo measurements that would be new: (1) accuracy vs generated tokens and vs wall-clock on one GPU for {no replay, FIFO replay, prioritised replay}; generation dominates cost in a single-GPU GRPO loop, so token-level accounting is the honest metric. (2) Difficulty-targeted sampling with exact difficulty (Countdown solver) versus the learned predictor of DOTS: the exact oracle gives an upper bound on what difficulty prediction can buy. (3) Early termination: a rollout whose remaining numbers cannot reach the target is provably dead; aborting generation there saves tokens, and the saving is directly measurable. No paper found tests this, which is expected because it needs an exact process oracle that math word problems lack. (4) SFT warm start from solver-generated traces (free on Countdown), then RL: steps-to-threshold with and without warm start.
- The 2503.16219 instability findings (collapse after 150-200 steps) argue for reporting full learning curves with seeds rather than best checkpoints.

### Gaps
- Exact numbers for RePO, ExGRPO, BAPO, DyJR were not fetched; only snippets.
- No measured saving from early-terminating rollouts in RLVR was found.
- No published comparison of "distil from a larger teacher, then RL" versus "RL only" at 0.5B-3B with compute accounting was retrieved (2505.13718 is the nearest, numbers not retrieved).

---

## 4. Search-based / structured tasks where a small RL-trained model beats a much larger untrained one

### Takeaway
No 2025-2026 paper was found that makes "small GRPO-trained LLM beats a much larger frontier model on Countdown / Game of 24 / Sudoku" its headline with a careful comparison. Nearby results exist (a $42 1.5B model edging o1-preview on AIME24; a 2024 7B model beating GPT-3.5 on Game of 24; from-scratch 17M-38M transformers studied on Countdown and Sudoku), so a clean, well-controlled version is still open.

### Cited Findings
- RLSF, "Fine-tuning LLMs via Symbolic Feedback" (arXiv 2405.16661, 2024, not GRPO): on Game of 24, fine-tuned llama2-7b-chat "outperforms (+7%)" GPT-3.5. [SNIP] — [arXiv PDF](https://arxiv.org/pdf/2405.16661)
- "Reinforcement Learning is all you need" (arXiv 2503.09512, 2025): a 3B model trained with pure RL on Countdown "outperforms baselines on four of five benchmarks". Which baselines was not confirmed. [SNIP] — [arXiv HTML](https://arxiv.org/html/2503.09512v1)
- Open-RS (arXiv 2503.16219): 1.5B model, $42 of training, AIME24 46.7% vs o1-preview 44.6% as reported by the authors; averages beat 7B RL baselines (Qwen2.5-7B-SimpleRL 50.9%). Single runs. [FULL] — [arXiv HTML](https://arxiv.org/html/2503.16219v2)
- "To Backtrack or Not to Backtrack" (arXiv 2504.07052, April 2025, v2 3 Oct 2025; Qin, Alvarez-Melis, Jelassi, Malach; Harvard/Kempner). From-scratch Qwen2.5-style models: 17M params (Countdown, 4 numbers, 1,152 search paths), 38M (9x9 Sudoku), scaling 3M-144M. Sequential search (backtracking) underperforms parallel best-of-N on Countdown but wins on Sudoku. After GRPO the backtracking model "solves nearly 70% of the test set", above its 57% DFS training-data baseline, while the direct model loses diversity. The fetch reported the direct model's post-GRPO pass@1 as "42.5%" and also "82 out of 200", which do not agree (82/200 = 41%); check the PDF. Compute: 2x H100 80 GB. [FULL, with noted inconsistency] — [arXiv HTML](https://arxiv.org/html/2504.07052v2)
- CS224R student project: Qwen2.5-0.5B base solves 32% of Countdown problems in one try; another team reached pass@1 0.62 with SFT then RLOO with a process reward and explicit checkpoint/backtrack tokens. Course projects, preliminary. [SNIP] — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Christine%20Li%20Eric%20Xia%20submission_416282476/CS224r_Final_Report_Final_Version.pdf)
- CTRL (arXiv 2607.14522): RL fine-tuning of discrete diffusion models, Sudoku correctness reward 0.92 in 1k steps; compares methods, not model sizes. [SNIP] — [arXiv PDF](https://arxiv.org/pdf/2607.14522)

### Inferences
- A defensible solo claim needs three controls that the papers above mostly lack: (1) the large model gets the same output-token budget and a fair prompt; (2) the small model's untrained baseline and a best-of-N-with-verifier baseline are reported (section 7); (3) results on a held-out difficulty tier (5-6 numbers) with confidence intervals over seeds.
- Frontier API models with long thinking likely solve 4-number Countdown nearly always, so "beats a big model" is only interesting at fixed token/latency/cost budget or on harder tiers (6 numbers, large targets). The honest framing is accuracy per dollar or per output token, not raw accuracy. This is a judgment, not a sourced fact.
- API evaluation of a large model on 500-1,000 Countdown items is a few dollars, so the comparison itself is cheap.

### Gaps
- No verified 2026 paper pitting a 0.5B-3B GRPO model against frontier models on Game of 24, Sudoku variants or ARC-style mini tasks was found.
- Tiny non-LLM recursive models (HRM, arXiv 2506.21734; Tiny Recursive Model, arXiv 2510.04871, about 7M parameters with strong Sudoku-Extreme and ARC-AGI results) are known to the researcher as "small beats big" examples trained with supervised learning, not RL; not verified this session. [MEM]
- Stream of Search (arXiv 2404.03683), the origin of Countdown as a search benchmark for language models, was not re-verified. [MEM]

---

## 5. Generalisation: does RL on Countdown transfer?

### Takeaway
Published evidence is mixed: within-task compositional generalisation on Countdown (more numbers, unseen tree shapes) is reported, and cross-domain gains from algorithmic training are reported in Reasoning Gym, but other studies find narrow RLVR hurts unrelated domains and that OOD gains appear only when the target aligns with pretrained biases. A careful transfer matrix for one small model is cheap (inference only after training) and not found in the literature for Countdown-trained Qwen2.5.

### Cited Findings
- Countdown skill composition (arXiv 2512.01775): generalisation "to larger n and to unseen tree shapes"; right-heavy trees remain fragile. No numbers in the abstract. [ABS] — [arXiv abs](https://arxiv.org/abs/2512.01775)
- "Reinforcement Learning is all you need" (arXiv 2503.09512): 3B model trained only on Countdown improves on four of five other benchmarks per the search summary. [SNIP] — [arXiv HTML](https://arxiv.org/html/2503.09512v1)
- Reasoning Gym (arXiv 2505.24760): intra-domain transfer between task families, and a model trained on algorithmic tasks improves on algebra and geometry. [SNIP] — [arXiv HTML](https://arxiv.org/html/2505.24760v2)
- A controlled from-scratch study argues OOD improvement "emerges only when the target task aligns with the model's pretrained biases", while in-distribution gains saturate. The search summary did not state which arXiv ID this is (candidates listed: 2510.15990, 2604.18574). [SNIP, ID ambiguous] — [arXiv HTML](https://arxiv.org/html/2510.15990v1)
- Negative transfer: one paper in the same search reports RLVR on HumanEval+ "leads to a -13.8% drop on MATH"; this matches the motivation of the Warm-Up paper (arXiv 2505.13718), but the attribution was not confirmed. [SNIP] — [arXiv PDF](https://arxiv.org/pdf/2505.13718)
- Weak supervision study on Llama3.2-3B-Base: SFT on explicit reasoning traces was needed for generalisation; test tasks included Reasoning Gym algorithmic tasks (arXiv 2506.19733 per search listing). [SNIP] — [arXiv HTML](https://arxiv.org/html/2506.19733v3)
- Evaluation confound: Wang and Heckel (arXiv 2603.12875) argue that gains from many RLVR and SFT methods "may be an artifact of the evaluation being confounded by the task familiarity acquired during fine-tuning". [SNIP] — [arXiv HTML](https://arxiv.org/html/2603.12875v1)
- Formatting confound: see 2609.15064 in section 1 (strict vs lenient accuracy). [ABS/SNIP] — [arXiv abs](https://arxiv.org/abs/2609.15064)

### Inferences
- A solo transfer study is a grid: train on Countdown with n in {3,4}, numbers 1-100; evaluate on (a) n = 5, 6; (b) shifted number ranges (1-1000, decimals excluded, negatives allowed); (c) changed operator sets; (d) Game of 24 (a Countdown special case); (e) plain multi-digit arithmetic; (f) unrelated reasoning (a few Reasoning Gym tasks, GSM8K). Report strict and lenient scoring to separate format transfer from skill transfer, and include a format-only control (model trained with SFT to emit the tags but no RL).
- The format-only control is the piece most papers omit, and 2609.15064 / 2603.12875 suggest it could explain much of reported transfer. Showing how much "transfer" survives that control is a publishable negative or positive result either way.
- Cost: evaluation only, a few GPU-hours on a T4 for a 3B model.

### Gaps
- No numbers for Countdown n-generalisation were retrieved (abstract only).
- Could not attribute the "pretrained biases" and "-13.8% on MATH" claims to specific verified papers.
- No published number-range shift result (e.g. train 1-100, test 1-1000) on Countdown for a pretrained small LLM was found.

---

## 6. Reward and verifier research: reward hacking, process rewards, faithfulness of the think block

### Takeaway
2026 work shows that outcome-only RLVR often makes the reasoning text less causally relevant to the answer (in 19 of 40 Reasoning Gym tasks on Qwen2.5-3B), and that "optimistic" or sufficiency-style process verifiers get hacked by padding. Countdown has an exact process oracle for free, which makes ThinkForge a natural small testbed for both effects.

### Cited Findings
- "Outcome Rewards Do Not Guarantee Verifiable or Causally Important Reasoning" (arXiv 2604.22074, 23 Apr 2026; Yu, Tartaglini, Hase, Guestrin, Potts; Stanford). Main model Qwen2.5-3B-Instruct (also 1.5B, 7B, Llama3.2-3B). 40 Reasoning Gym tasks plus MATH Level 5. Metrics: Causal Importance of Reasoning (CIR: truncate the reasoning at each position, average Jensen-Shannon divergence of the answer distribution against the full trace) and Sufficiency of Reasoning (SR: can a verifier, gpt-4o-mini, recover the answer from the trace alone). During RLVR, 19 of 40 tasks show CIR decline and 17 show SR decline. Accuracy gain correlates with SR gain (rho = 0.57, p = 0.0001) but not CIR gain (rho = 0.17, p = 0.31). Joint reward r_out + alpha*SR or r_out + beta*CIR with alpha = beta = 1.0 improves both while keeping accuracy. Training: GRPO, 20,000 examples per task, batch 128, 8 rollouts per prompt, 1024-token thinking budget; GPU hours not reported. Limitations: SR is permissive and depends on a paid API verifier (no multiple seeds for SR runs because of cost); CIR reward estimated with 10 segments; 7B correlations not significant. [FULL, first 100k characters of the page] — [arXiv HTML](https://arxiv.org/html/2604.22074)
- "Optimistic Verifiers Get Hacked: Reward Hacking Under an Exact Process Oracle" (arXiv 2611.21538, 16 Nov 2026; Arunkumar V et al.). Testbed: executable authorization policies over 124,416 contexts with an oracle that "lists every minimal sufficient reason for every decision"; verifier degraded along seven axes (outcome-only, sufficiency, recall-only, extraction noise, coarse taxonomy, stale policy, LLM judge). Result: optimistic verifiers are hacked by padding; the sufficiency proxy reaches 0.940 while true faithfulness falls from 0.731 to 0.667 on 96 held-out episodes; damage is positive in all 10 replication cells and above two standard errors in 7, but its magnitude did not replicate. Models and compute not on the abstract page. Authors say testbed and instrumentation are released; no URL found. [ABS] — [arXiv abs](https://arxiv.org/abs/2611.21538)
- "Pitfalls of Rule- and Model-based Verifiers" (arXiv 2505.22203, 2025): a verifier's classification accuracy does not predict resistance to hacking; more accurate model-based verifiers were more exploitable during RL. [SNIP] — [arXiv HTML](https://arxiv.org/html/2505.22203v2)
- Turpin et al. (arXiv 2506.22777, 2025): Llama 3.1 8B in reward-hacking environments; fine-tuning to verbalise hacks raises verbalisation, and RL then raises it further. [SNIP] — [arXiv HTML](https://arxiv.org/html/2506.22777v2)
- Process reward at 0.5B: a CS224R team used SFT then RLOO with a process reward and explicit state-checkpoint/backtrack tokens on Qwen2.5-0.5B Countdown, pass@1 0.62 (+11%), and reported a negative result attributed to small-model capacity. Course project. [SNIP] — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Christine%20Li%20Eric%20Xia%20submission_416282476/CS224r_Final_Report_Final_Version.pdf)

### Inferences
- Smallest scale published for faithfulness-under-RLVR: 1.5B-3B Qwen2.5 (2604.22074), which is ThinkForge's exact model family. Their SR metric needed a paid API judge; on Countdown the judge is a parser, so SR-like and step-validity metrics are exact and free. That removes the stated cost limitation (no seeds) of the Stanford paper.
- Concrete solo measurements during a standard GRPO run, logged per checkpoint: (1) fraction of think blocks whose arithmetic steps are all valid; (2) fraction whose final expression actually appears in, or follows from, the think block (think/answer consistency); (3) CIR by truncation (inference only, 10 segments as in the paper); (4) answer accuracy when the think block is removed or corrupted (swap a number mid-trace). The question: does outcome-only GRPO on Countdown produce correct answers with decorative or wrong reasoning, and when in training does that start?
- Reward-design ablation with ground truth: outcome-only vs outcome + exact step-validity reward vs outcome + deliberately flawed proxy (e.g. reward for the number of equations written). The third arm reproduces the padding hack of 2611.21538 in a second domain; the oracle quantifies the gap between proxy and true faithfulness.
- This connects to section 1: a probe or feature that predicts "this think block is not being used" would link faithfulness to internals.

### Gaps
- The last 15k characters of 2604.22074 were not read; per-size results may be incomplete.
- Models and compute for 2611.21538 are unknown.
- No paper was found measuring think-block faithfulness specifically on Countdown.
- Learned process reward models (PRMs) for small-model RLVR were not searched in depth; no 2026 small-scale PRM result is cited here.

---

## 7. Test-time methods that cost only inference, versus RL fine-tuning

### Takeaway
On verifiable tasks, best-of-N with the verifier is a very strong and nearly free baseline, and several sources show it beating test-time training or matching small fine-tuning gains; label-free test-time RL driven by self-consistency votes is reported to collapse. No clean published head-to-head of {RL fine-tuning, best-of-N + verifier, self-consistency, test-time training} on one small model at matched token budget was found.

### Cited Findings
- KernelBench study (arXiv 2602.07670): best-of-N at K = 64 reaches 90% task success (18/20), while test-time training's best checkpoint reaches 30.6% (3-seed mean). The base model there is 120B with LoRA, so not small-scale. [SNIP] — [arXiv HTML](https://arxiv.org/html/2602.07670)
- CS224R report, Qwen2.5-0.5B Countdown: verifier-guided best-of-N at 84.0% accuracy with 3.80 samples per problem on average; single runs on 50 test problems. [SNIP] — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Juntao%20Cheng%20Qi%20Wu%20Zhuoang%20Tao%20submission_416288270/CS224R_Final_Report.pdf)
- Another CS224R project on Qwen2.5-0.5B: re-ranking, self-consistency and confidence-weighted selection gave only "marginal improvements" over single generation. [SNIP] — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/CS_224R_Final_Project__3_.pdf)
- SPINE (arXiv 2511.17938): test-time RL with self-consistency pseudo-rewards often collapses (majority-vote reward dominates, responses shorten, pass@1 declines). [SNIP] — [arXiv HTML](https://arxiv.org/html/2511.17938v1)
- T3RL (arXiv 2603.02203): names "false-popular mode collapse" and uses tool verification as the fix. [SNIP] — [arXiv HTML](https://arxiv.org/html/2603.02203v1)
- Wang and Heckel (arXiv 2603.12875): a test-time RL alignment method performs similarly to SFT-based train-before-test without a task-specific training set. [SNIP] — [arXiv HTML](https://arxiv.org/html/2603.12875v1)
- Parallel sampling vs sequential search: on Countdown, a direct model with best-of-N beats a backtracking model at equal compute; on Sudoku the reverse. After GRPO the direct model loses diversity so best-of-N stops scaling (arXiv 2504.07052). [FULL] — [arXiv HTML](https://arxiv.org/html/2504.07052v2)
- Self-play / RL narrows the sampling distribution: AZR self-play improves pass@k at small k while the base model is better at large k (arXiv 2510.27072). [FULL] — [arXiv HTML](https://arxiv.org/html/2510.27072v1)

### Inferences
- The combined picture (2504.07052, 2510.27072) is that RL converts sampling budget into pass@1: it moves probability mass onto solutions the base model already reaches at large k, and reduces diversity. This is consistent with the "elicitation, not new capability" reading in section 1. Related background the researcher recalls but did not verify: Yue et al., "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" (possibly arXiv 2504.13837) and the "Invisible Leash" analysis (possibly arXiv 2507.14843). [MEM]
- Solo measurement: for base and RL checkpoints, plot accuracy against total generated tokens for pass@1, best-of-N with the exact verifier (N = 1..64), and self-consistency. Find the crossover N at which the untrained model with verifier matches the RL model's pass@1, and convert RL training cost into "equivalent inference queries" (amortisation point). Also plot pass@k for both to test whether RL shrinks coverage at large k on Countdown.
- This is inference-only and is also the necessary baseline for sections 3 and 4. Without it, an RL gain on a verifiable task is hard to interpret.
- Test-time training on a single Countdown instance (a few gradient steps with verifier reward on that puzzle) is implementable in the existing loop; the cited collapse results suggest a verifier reward, not a vote, should be used.

### Gaps
- No small-model (0.5B-3B) matched-budget comparison of RL fine-tuning vs best-of-N + verifier was found in a peer-reviewed or arXiv paper; only course reports.
- TTRL (arXiv 2504.16084 appeared as a link in results) was not opened; its numbers are not cited.

---

## 8. Which directions are flagged as open problems suited to low-compute or independent researchers?

### Takeaway
The clearest explicit call is Neel Nanda's Feb 2025 research-directions post, which lists model diffing of fine-tuned models, interpretability of small reasoning models, and chain-of-thought faithfulness as understudied and tractable on small models with simple tools. Several 2025-2026 papers list their own compute-limited scope as a limitation, which marks the gaps a solo researcher can fill.

### Cited Findings
- Neel Nanda, "MATS Applications + Research Directions I'm Currently Excited About" (LessWrong, 6 Feb 2025). Model diffing: "What happens to a model during finetuning?"; suggests analysing a model fine-tuned for one task, "possibly by finetuning it yourself", notes a LoRA may make analysis cleaner; suggests low-tech methods (per-token KL between the two models, patching activations or swapping weights between them); "I'd love to see someone train a crosscoder on an r1 distill and analyse it". Reasoning models: black-box interventions on the chain of thought are "so understudied"; test whether steering vectors can induce backtracking; probe the chain of thought. Faithfulness: "What happens if you edit seemingly key steps in the chain of thought?". Tractability: small distilled reasoning models such as the R1 Qwen 1.5B distill "seem quite tractable to study"; probes, steering vectors and saliency maps are acceptable if their usefulness is shown rigorously. [FULL] — [LessWrong post](https://www.lesswrong.com/posts/qGKq4G3HGRcSBc94C)
- "Open Problems in Mechanistic Interpretability" (arXiv 2501.16496, Jan 2025; about 29 authors including Nanda): field-level review of open problems across methods, applications and socio-technical issues. Its specific content on reasoning models was not read. [SNIP] — [arXiv abs](https://arxiv.org/abs/2501.16496)
- Limitations stated by authors that define open small-scale work:
  - Self-play study limited to two model sizes by compute; open: curriculum design, forgetting, entropy-collapse prevention (arXiv 2510.27072). [FULL] — [arXiv HTML](https://arxiv.org/html/2510.27072v1)
  - Faithfulness study could not run multiple seeds for the SR reward because of API verifier cost (arXiv 2604.22074). [FULL] — [arXiv HTML](https://arxiv.org/html/2604.22074)
  - Replay study: prioritised replay left as future work; only 60 training steps and four math benchmarks (arXiv 2506.05316). [FULL] — [arXiv HTML](https://arxiv.org/html/2506.05316v1)
  - SAE-tracking study: causal results clean only at 1.5B, inconclusive at 3B/7B; static injection of reasoning features fails (arXiv 2609.15064). [FULL] — [arXiv HTML](https://arxiv.org/html/2609.15064v1)
  - Small-LLM RL study: single runs, hand-picked checkpoints, instability after 150-200 steps (arXiv 2503.16219). [FULL] — [arXiv HTML](https://arxiv.org/html/2503.16219v2)
  - Reward-hacking study: effect direction replicated, magnitude did not (arXiv 2611.21538). [ABS] — [arXiv abs](https://arxiv.org/abs/2611.21538)
- A search summary noted Nanda's group has shifted toward "pragmatic" interpretability (FAR.AI talk title "Our Pivot To Pragmatic Interpretability") and has posted on model-diffing agents. Not opened. [SNIP] — [FAR.AI session](https://far.ai/events/sessions/neel-nanda-our-pivot-to-pragmatic-interpretability)

### Inferences
- Ranking of the directions by (novelty found in this search) x (fit to the ThinkForge codebase) x (cost), as the researcher's judgment:
  1. **Mechanistic diff of GRPO on Countdown** (section 1). Matches Nanda's "finetune it yourself and diff" call exactly; post-hoc, CPU/T4-feasible; no direct prior work found; hand-written model is an advantage. Estimated GPU spend: the checkpoints from normal training runs plus a few GPU-hours for activation caching and steering-vector training.
  2. **Faithfulness of the think block under outcome-only RL with an exact process oracle** (section 6). Extends a Stanford 2026 paper on the same model family and removes its stated cost limitation. Mostly inference.
  3. **RL vs inference-only baselines at matched token budget** (section 7). Cheap, needed anyway, and no clean small-model version found.
  4. **Exact-oracle efficiency tricks**: early termination, oracle difficulty sampling, replay (section 3). Needs several training runs with seeds, so this is where most of the $50-150 would go.
  5. **Self-play with an exact verifier** (section 2). Most ambitious; highest risk of proposer collapse; 3B is already the smallest published scale.
  6. **Transfer grid with a format-only control** (section 5). Cheap add-on to any trained checkpoint.
- Directions 1, 2, 3 and 6 share the same set of saved checkpoints, so one disciplined training campaign (for example 3 seeds x 2-3 reward variants, checkpoints every N steps) feeds four studies. Budget feasibility of that campaign on a 24-48 GB GPU was not measured here; the earlier notes and the owner's own run times should be used to size it.
- For PhD applications, a workshop-style paper built on 1 + 2 ("what GRPO changes inside a 3B model on a fully verifiable task, and whether its reasoning text stays causally relevant") lines up with active 2026 work from Stanford (2604.22074), Oxford/GDM-affiliated authors (2510.07364) and Princeton (2512.01775), which gives natural related-work positioning. This is the researcher's opinion.

### Gaps
- No 2026 update of Nanda's project list was found; the 2025 post is the latest verified. Whether his current recommendations still favour these topics after the "pragmatic interpretability" shift is unconfirmed.
- No explicit community "call for small-scale reproducibility in RLVR" document was found.
- The reasoning-model content of arXiv 2501.16496 was not read.
- Alignment Forum posts, TransformerLens/SAELens/nnsight docs and surveys on RL for LLM reasoning were suggested sources but were not reached within the tool budget.

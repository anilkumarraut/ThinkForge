# GRPO Algorithm Variants and RL-for-Reasoning Training Techniques (2025 - Dec 2026)

Verification legend used throughout:
- **[full text]** = I read the paper's HTML full text or the repo page this session.
- **[abstract]** = only the arXiv abstract page was read.
- **[snippet]** = only a search-result snippet was seen; treat numbers as unverified until the paper is opened.
- **[memory, unverified]** = arXiv ID or detail recalled from background knowledge, not confirmed this session. Check before citing.

Target setting for feasibility judgments: fork of GRPO-Zero (~1,200 lines PyTorch, Qwen2.5-3B-Instruct, Countdown task, one 24-48 GB GPU, $50-150).

---

## 1. What exactly do these methods change, and what do they claim?

### Takeaway
Nearly every "GRPO variant" is GRPO with one or two knobs changed among: (a) the advantage (std division on/off, baseline choice, difficulty reweighting), (b) loss aggregation (per-sample vs per-token vs constant length normalization), (c) the importance ratio/clipping (token-level, sequence-level, asymmetric, or removed), (d) which groups/rollouts are trained on (dynamic sampling, pruning, replay), and (e) KL/entropy regularization. Headline gains are mostly reported on 7B-32B models with multi-GPU clusters, and gains from estimator-level changes are typically 1-3 points, which is within seed noise at small scale.

### Cited Findings

#### 1a. Baseline and the "big four"

- **Original GRPO (DeepSeekMath, arXiv 2402.03300, Feb 2024).** Critic-free PPO variant: sample G outputs per question, advantage = (r_i - mean(r)) / std(r) within the group, PPO clipped surrogate with token-level importance ratio, averaged 1/|o_i| per response then 1/G per group, plus a KL penalty to a reference policy with coefficient beta. [memory, unverified this session; formula is restated consistently by DAPO and GSPO full texts below] — [DeepSeekMath](https://arxiv.org/abs/2402.03300)
- **GRPO-Zero codebase (the fork target).** Qwen2.5-3B-Instruct on Countdown; reward = 0.1 format + 1.0 correct answer; advantage is per-question (r - mean)/std applied to every token; token-level loss (every token weighted equally); **no KL term** (no reference model in memory); **only one policy update per iteration**, so the PPO surrogate reduces to vanilla per-token policy gradient; optional `skip_unfinished_episodes` (off by default); 24 GB config offloads the optimizer to CPU; default targets one A40 48 GB at about $0.44/hr on RunPod, "a few hours to get good results". No results table and no dtype statement on the README. [full text of README] — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)
- **DAPO (arXiv 2503.14476, 18 Mar 2025; v2 20 May 2025).** Four changes plus KL removal [full text]:
  - *Clip-Higher*: decoupled clip range, eps_low = 0.2, eps_high = 0.28 (only the upper bound is raised, to let low-probability tokens grow and delay entropy collapse).
  - *Dynamic sampling*: over-sample and drop prompts whose G responses are all correct or all wrong; keep sampling until the batch is full of mixed-outcome prompts. Formally the objective carries the constraint 0 < |{correct o_i}| < G.
  - *Token-level loss*: normalize by 1/sum_i|o_i| over the whole group instead of GRPO's (1/G) sum_i (1/|o_i|), so each token (not each response) gets equal weight.
  - *Overlong reward shaping (soft overlong punishment)*: R_length = 0 if |y| <= L_max - L_cache; ((L_max - L_cache) - |y|)/L_cache in the cache band; -1 if |y| > L_max. L_max = 16,384, L_cache = 4,096. Separate "overlong filtering" masks loss on truncated samples.
  - *KL removed*, argued unnecessary because long-CoT reasoning policies should be free to diverge from init.
  - Settings: G = 16, prompt batch 512, mini-batch 512 (16 gradient updates per rollout step), lr 1e-6 constant with 20-step warmup, AdamW. Advantage keeps std normalization.
  - Ablation on Qwen2.5-32B, AIME24 avg@32: naive GRPO 30 -> + overlong filtering 36 -> + clip-higher 38 -> + soft overlong punishment 41 -> + token-level loss 42 -> + dynamic sampling 50. Reference DeepSeek-R1-Zero-Qwen-32B = 47; DAPO claims 50 with 50% of the training steps. Compute (GPU count/hours) not stated in the paper text read.
  — [DAPO](https://arxiv.org/html/2503.14476v2)
- **Dr. GRPO ("Understanding R1-Zero-Like Training: A Critical Perspective", arXiv 2503.20783, 26 Mar 2025; v2 6 Oct 2025).** [full text]
  - Identifies two biases: *response-level length bias* from the 1/|o_i| term (favors short correct answers; penalizes long incorrect answers less, so wrong answers grow longer) and *question-level difficulty bias* from dividing by group std (up-weights very easy / very hard questions, whose std is small).
  - Fix: remove both 1/|o_i| and the std division; in code, replace `mask.sum(axis=dim)` in `masked_mean` with a constant (e.g. the generation budget). KL assumed beta = 0 throughout.
  - Ablation (App. C): variants Dr. GRPO, GRPO w/o length norm, GRPO w/o std norm, vanilla GRPO. Removing either term beat vanilla on training reward and eval accuracy; the length term has the larger effect on response length; gains described as statistically significant across three independent runs.
  - Models: Dr. GRPO experiments on Qwen2.5-1.5B and Qwen2.5-Math-1.5B; final recipe Oat-Zero on Qwen2.5-Math-7B reaches 43.3% AIME24. Compute: 8 x A100, about one day per experiment (27 h for the final recipe).
  - Also: templates set starting accuracy but RL converges to about 40% regardless given a suitable question set; with the Qwen-Math template, training on GSM8K (8k easy questions) gave the best final performance.
  — [Dr. GRPO paper](https://arxiv.org/html/2503.20783v2)
- **GSPO (Group Sequence Policy Optimization, Qwen team, arXiv 2507.18071, 24 Jul 2025).** [full text]
  - Sequence-level importance ratio s_i = (pi_theta(y_i|x) / pi_old(y_i|x))^(1/|y_i|), i.e. exp(mean per-token log-ratio). Objective: (1/G) sum_i min(s_i A_i, clip(s_i, 1-eps, 1+eps) A_i). Whole responses are clipped, not tokens.
  - Advantage still (r - mean)/std.
  - Clip ranges: GSPO 3e-4 left / 4e-4 right; GRPO baseline 0.2 / 0.27. Ranges differ by orders of magnitude because the ratio is length-normalized.
  - GSPO-token variant: s_{i,t} = sg[s_i] * pi_theta(y_{i,t}) / sg[pi_theta(y_{i,t})], numerically equal to s_i but permitting per-token advantages.
  - Claims: GSPO clips about two orders of magnitude more tokens than GRPO yet trains more efficiently (read as evidence that GRPO token-level gradients are noisy); GRPO on MoE (Qwen3-30B-A3B) needed Routing Replay because ~10% of activated experts change per update, GSPO did not.
  - Model: Qwen3-30B-A3B-Base cold-start. Group size and compute not stated. Each rollout batch split into four mini-batches.
  — [GSPO](https://arxiv.org/html/2507.18071v2)

#### 1b. Advantage / baseline / normalization variants

- **"GRPO, Dr. GRPO, and DAPO Are Three Operations on One Number" (arXiv 2607.00152, 30 Jun 2026).** Claims that for binary rewards, the group std equals the size of the update; GRPO divides by it, Dr. GRPO does not, DAPO drops groups where it is zero. Std is largest for evenly split groups and zero for unanimous ones. Tested on Big-Math and "a controlled training run"; models not named in the abstract. [abstract] — [arXiv 2607.00152](https://arxiv.org/abs/2607.00152)
- **"Your Group-Relative Advantage Is Biased" / HA-DW (arXiv 2601.08521, Jan 2026; v3 Oct 2026).** Claims mean-centered group advantage under binary reward is biased: correct answers on hard prompts get under-estimated positive advantage, wrong answers on easy prompts get insufficiently negative advantage. Fix: History-Aware Adaptive Difficulty Weighting, a running capability anchor C_t (Kalman-style update with batch accuracy), difficulty diff_t = p_hat_t - C_t, and a multiplicative weight Phi = lambda_scale * exp(D * |diff_t|) on each advantage. Plug-in for GRPO/GSPO/DAPO. Gains: Qwen3-4B GRPO 46.5 -> 48.7; Qwen3-8B GRPO 49.6 -> 52.5; Qwen3-8B DAPO 50.7 -> 53.4; LLaMA-3.2-3B-Instruct GRPO 25.7 -> 27.1 (math avg over five benchmarks). Compute: 8 x A100, G = 8. [full text, first 100k chars] — [arXiv 2601.08521](https://arxiv.org/html/2601.08521)
- **GDPO (NVIDIA, arXiv 2601.05242, 8 Jan 2026).** For multi-reward setups: normalize each reward component separately within the group, sum, then batch-normalize, instead of summing rewards first. Includes a "GRPO w/o std" arm (see section 3). Gains on Qwen2.5-1.5B-Instruct tool calling: GRPO 30.18% avg acc / 76.33% correct format vs GDPO 32.81% / 80.66% (five runs). 3B: GRPO 39.20% vs GDPO 40.87%. [full text] — [GDPO](https://arxiv.org/html/2601.05242)
- **Leave-one-out (RLOO) baseline.** GRPO includes sample i in its own baseline, which shrinks its advantage; the expected gradient is scaled by (G-1)/G relative to leave-one-out. [snippet, secondary explainer] — [GRPO explainer](https://victordibia.com/explainers/grpo/); [Learn AI wiki](https://ai.miraheze.org/wiki/Group_Relative_Policy_Optimization)
- **Prism-GRPO (arXiv 2608.17423, Aug 2026).** Uses leave-one-out baseline with no std division, plus a dynamic-sampling filter for same-outcome groups; target is VLA policies, not text reasoning. [snippet] — [Prism-GRPO](https://arxiv.org/pdf/2608.17423)
- **REINFORCE++.** Global (batch) mean and global std as baseline/scale instead of per-group. [secondary survey only; arXiv ID not confirmed] — [The GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)
- **GPG (Group Policy Gradient, arXiv 2504.02546, Apr 2025).** Strips GRPO down to a plain policy gradient with group-normalized reward, no surrogate ratio/clipping and no KL; reports within-group reward normalization beats batch normalization. Evaluated on Qwen2.5-Math-7B. [snippet] — [GPG](https://arxiv.org/pdf/2504.02546)
- **GRPO-LEAD (arXiv 2504.09696, Apr 2025; v2 Sep 2025).** Three reward/advantage changes: length-dependent accuracy reward (concise correct answers rewarded more), explicit penalty for incorrect answers, difficulty-aware advantage reweighting. Evaluated on 14B-scale models per the secondary survey. [snippet] — [GRPO-LEAD](https://arxiv.org/abs/2504.09696v1); [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)
- **lambda-GRPO (arXiv 2510.06870, Oct 2025).** Learnable token-preference parameter lambda that interpolates the length weighting between GRPO-style (per-sample mean) and DAPO-style (per-token) aggregation. Claimed gains over GRPO on Qwen2.5 1.5B / 3B / 7B: +1.9% / +1.0% / +1.7% average accuracy. [snippet] — [lambda-GRPO](https://arxiv.org/html/2510.06870v2)
- **SEED-GRPO.** Uncertainty-aware (semantic-entropy) advantage scaling; survey lists AIME24 56.7 and MATH-500 83.4 on Qwen2.5-7B, single-team report. [secondary survey only] — [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)

#### 1c. Importance ratio / clipping / off-policy variants

- **"Is the Importance Ratio Necessary for Stable RL in LLMs?" / LGPO (KRAFTON + UW-Madison, arXiv 2611.15404, 11 Nov 2026).** [full text, first 100k chars]
  - Claim: removing the importance-sampling correction does not hurt stability; the stabilizer is the clipping trust region. In **fully on-policy training (one update per batch) the ratio is identically 1, clipping never fires, and GRPO collapses**. Adding KL = 0.001 did not prevent collapse (reward fell to zero around step 900).
  - LGPO: replace ratio clipping with a stop-gradient gate that drops a sample if its mean token log-likelihood under the current policy exceeds tau (tau = -0.15). No old-policy or reference log-probs required.
  - **Countdown setup with Qwen2.5-3B-Instruct**: verl, AdamW lr 1e-6, 10 warmup steps, weight decay 0.1, prompt batch 128, mini-batch 64, 2 updates per batch, G = 8, no KL; 300 steps for ablations, 500 for main runs, 800 for fully on-policy; 2 x H100.
  - Results: Qwen2.5-3B-Instruct math avg GRPO 25.5 vs LGPO 26.0; Qwen2.5-Math-1.5B 33.0 vs 34.0; LGPO about 18% faster per epoch (2.85 h vs 3.37 h). Dr. GRPO decomposition on Countdown after 300 steps: final reward 0.74 (Dr. GRPO), 0.71 (w/o IS correction), 0.73 (w/o clipping). LGPO gates 24.7% of Countdown training tokens vs 1.6% clipped under GSPO. LGPO keeps entropy higher than GRPO.
  - Seeds: number of seeds and run-to-run variance **not reported**.
  — [arXiv 2611.15404](https://arxiv.org/html/2611.15404)
- **Mu-GRPO ("How Off-Policy Can GRPO Be?", arXiv 2605.17570, May 2026).** Fixes generated rollouts and varies batch size; smaller batches mean more updates but more staleness. Batch 32 scored 44.2% avg vs 41.9% for batch 256. [snippet] — [Mu-GRPO](https://arxiv.org/pdf/2605.17570)
- **CISPO (MiniMax-M1).** Clips the importance-sampling weight (with stop-gradient) rather than the token update, so no token's gradient is zeroed. A 2026 Qwen3-8B HealthBench comparison reported DAPO 45.20, GSPO 44.26, CISPO 42.35 (single setup). [snippet; originating MiniMax-M1 arXiv ID 2506.13585 is memory, unverified] — [UNIPO](https://arxiv.org/pdf/2605.11549); [Turing Post overview](https://www.turingpost.com/p/reasoning-rl-in-2026)
- **DHPO.** Described as blending token-level GRPO and sequence-level GSPO ratios. [snippet, secondary only; no arXiv ID found] — [Turing Post overview](https://www.turingpost.com/p/reasoning-rl-in-2026)
- **ROVER ("Random Policy Valuation is Enough", arXiv 2509.24981, 29 Sep 2025).** Not a GRPO tweak: evaluates the Q-function of a uniform random policy, parameterized as rho(log pi_theta - log pi_old), and samples from softmax over Q; rewards mean-centered across the group and broadcast to tokens. **Countdown with Qwen2.5-3B (TinyZero dataset, 1,024 test problems)**: surpasses GRPO, GRPO + KL, and GRPO + clip-higher after about 400 steps; found 17 distinct correct equations for a sample problem vs 3 for GRPO. Math: about +8.2 pass@1 and +16.8 pass@256 over the best baseline on AIME24/25/HMMT25 with Qwen3-8B/4B. [full text, first 100k chars; numeric Countdown table not visible] — [ROVER](https://arxiv.org/html/2509.24981)

#### 1d. Sampling efficiency: which rollouts to train on

- **CPPO (Completion Pruning Policy Optimization, arXiv 2503.22342, Mar 2025).** Prune completions with low |advantage| before the backward pass, then refill freed GPU capacity with extra prompts (dynamic completion allocation). Claims up to 7.98x speedup on GSM8K and 3.48x on MATH with equal or better accuracy (another abstract version says 8.32x / 3.51x). [snippet] — [CPPO](https://arxiv.org/abs/2503.22342)
- **Unbiased Dynamic Pruning (arXiv 2603.04135, Mar 2026).** Follow-up arguing naive pruning biases the gradient; proposes an unbiased correction. [snippet, title only] — [arXiv 2603.04135](https://arxiv.org/html/2603.04135)
- **"It Takes Two: Your GRPO Is Secretly DPO" / 2-GRPO (arXiv 2510.00977, Oct 2025; v3 May 2026).** [full text, first 100k chars]
  - Claim: GRPO works mainly through an implicit contrastive objective (control variate), not accurate value baselines. With G = 2, a disagreeing pair gets advantages +1/-1 and agreeing pairs are discarded. 2-GRPO+RS resamples new prompts to replace discarded groups.
  - Results (Mean@32 over five math benchmarks, trained on MATH): Qwen-1.5B 2-GRPO 33.37 vs 16-GRPO 34.31; Qwen-7B 40.43 vs 39.94. 2-GRPO keeps 97.6% of 16-GRPO performance with 12.5% of rollouts and 21.0% of the training time (1.5B: 2.05 h vs 8.53 h).
  — [It Takes Two](https://arxiv.org/html/2510.00977)
- **POPO (Group Prioritized Off-Policy Optimization, arXiv 2606.01281, Jun 2026).** Keep only non-zero-variance groups and refill the batch from a replay buffer, without extra rollouts. [snippet] — [POPO overview](https://www.alphaxiv.org/overview/2606.01281)
- **Rollout-Level Advantage-Prioritized Experience Replay (arXiv 2606.04560, 3 Jun 2026; Findings of EMNLP 2026).** Replay buffer of individual rollouts with age eviction (tau_max steps), fresh-anchored batches (fresh on-policy rollouts plus separately drawn replay), and sampling proportional to |advantage|. Qwen3-Base at three scales; +1.66 pp on a five-benchmark math average at 4B; positive at every scale. Search snippet (not confirmed in abstract) says the mixed-reward fraction of fresh rollouts is about 34% for the 0.6B model. [abstract + snippet] — [arXiv 2606.04560](https://arxiv.org/abs/2606.04560)
- **HORA ("Where to Spend Rollouts", arXiv 2605.07114, May 2026).** Same total rollout budget, non-uniform group sizes across prompts by hit-utility; experiments use G = 32, bfloat16. [snippet] — [HORA](https://arxiv.org/pdf/2605.07114)
- **C-GRPO (arXiv 2611.05591, Nov 2026, NeurIPS 2026).** Adaptive stopping of rollouts per prompt using conformal thresholds instead of a fixed G. [snippet] — [C-GRPO](https://arxiv.org/abs/2611.05591)
- **WS-GRPO (arXiv 2602.17025, Feb 2026).** Converts terminal rewards into correctness-aware signals on partial trajectories to shorten rollouts. [snippet] — [WS-GRPO](https://arxiv.org/abs/2602.17025v1)
- **Selective Rollout (arXiv 2605.05802, May 2026).** Mid-trajectory termination; 19 of 20 gated groups were zero-variance anyway. [snippet] — [Selective Rollout](https://arxiv.org/pdf/2605.05802)
- **T-Rex-V2 appendix (arXiv 2611.38571, Nov 2026).** Compares zero-advantage handling strategies, including replacing one failed response in an all-wrong group with a verified successful trajectory for the same prompt. [snippet] — [T-Rex-V2](https://arxiv.org/pdf/2611.38571)

#### 1e. Entropy, exploration and token-weighting variants

- **ERPO (Token-Level Entropy-Regulated Policy Optimization, arXiv 2603.28204, Mar 2026)** and **EP-GRPO (Entropy-Progress Aligned GRPO, arXiv 2605.04960, May 2026).** Entropy-aware token-level credit/regulation. [snippet, titles only; mechanisms and numbers not verified] — [ERPO](https://arxiv.org/pdf/2603.28204); [EP-GRPO](https://arxiv.org/pdf/2605.04960)
- **GTPO / GRPO-S.** Token-level credit with entropy weighting. [secondary survey only] — [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)
- **GRPO-SG (Sharpness-Guided GRPO via probability shaping, arXiv 2511.00066, Nov 2025; v4).** Down-weights tokens likely to produce very large gradients using token-confidence weights. [snippet] — [GRPO-SG](https://arxiv.org/html/2511.00066v4)
- **N-GRPO (arXiv 2606.10768, Jun 2026).** Mixes neighboring token embeddings during rollouts for exploration; tested on DeepSeek-R1-Distill-Qwen models. [snippet] — [N-GRPO](https://arxiv.org/abs/2606.10768)
- **Premature-confidence shaping (arXiv 2605.24396, May 2026).** Trains Qwen2.5-3B with GRPO on Countdown at two difficulty levels; progressive confidence shaping vs vanilla GRPO, measured by pass@K. [snippet] — [arXiv 2605.24396](https://arxiv.org/pdf/2605.24396)
- **RiskPO.** Exploration via a risk measure (MVaR) instead of mean objective. [secondary survey only] — [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)

#### 1f. Methods requiring a critic or heavier infrastructure

- **VAPO.** Value-model-based (critic) PPO variant; survey lists AIME24 60.4 on Qwen2.5-32B with an "enhanced critic", single arXiv report. [secondary survey; arXiv ID 2504.05118 is memory, unverified] — [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)
- **SPO (segment-level credit assignment), S-GRPO (decaying length rewards, MATH-500 +6.1% on Qwen2.5-7B), BRPO (budget-constrained length), Critique-GRPO (natural-language critiques), Training-Free GRPO (context-space optimization, no weight updates).** [secondary survey only, no arXiv IDs confirmed] — [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)
- **Head-to-head caveat from the survey itself:** "Different methods use different training data and hyperparameters", so its result column is not comparable across rows. — [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)

### Inferences
- The catalogue reduces to roughly five independent switches, which is what makes a factorial ablation in a single small codebase meaningful: std division, length aggregation, baseline (mean vs leave-one-out), zero-variance handling, and regularizer (KL / entropy / clip).
- GRPO-Zero is already a hybrid, not "vanilla GRPO": it has DAPO's token-level loss and no KL, GRPO's std normalization, and a single on-policy update. A fork must document this starting point or comparisons to "GRPO" will be mislabeled.
- Because GRPO-Zero does one update per rollout batch, the importance ratio is 1 and **clip-higher, GSPO's sequence ratio, and CISPO are all no-ops** unless the fork first adds multiple mini-batch updates per rollout batch (which requires storing old log-probs). This follows from the LGPO paper's on-policy observation combined with the GRPO-Zero README.

### Gaps
- **SRPO and KRPO:** two searches returned no arXiv page for either. From memory (unverified): KRPO = "Kalman Filter Enhanced GRPO" (possibly arXiv 2505.07527), replacing the group-mean baseline with a Kalman-filtered running baseline; SRPO = a reflection-aware multimodal RL paper (possibly arXiv 2506.01713). Neither was confirmed; do not cite without checking.
- **SPO and VAPO:** only seen via a community survey page with no IDs. Recalled IDs (SPO possibly 2505.23564; VAPO possibly 2504.05118) are unverified.
- DAPO and GSPO papers do not state GPU counts or GPU-hours in the text read.
- Original GRPO paper (2402.03300) was not re-fetched; its formula is taken from restatements in DAPO/GSPO and from memory.
- ERPO, EP-GRPO, C-GRPO, WS-GRPO, POPO, HORA, Mu-GRPO, CPPO: mechanisms and numbers come from search snippets only.
- No dedicated peer-reviewed survey of GRPO variants was found; the "GRPO Family" page and the Turing Post article are community/secondary sources.

---

## 2. Which changes are a few lines of code versus major infrastructure?

### Takeaway
Roughly a dozen published changes are 1-30 line edits to the advantage or loss function of a GRPO-Zero-style codebase; anything involving the importance ratio needs a moderate refactor (multi-update loop with stored old log-probs); critics, MoE routing, 16k-token rollouts, and distributed rollout servers are out of scope for one GPU.

### Cited Findings

**Tier A: few lines (advantage / loss only)**
- Std division on/off (GRPO vs Dr. GRPO): delete the divide. — [Dr. GRPO](https://arxiv.org/html/2503.20783v2)
- Length aggregation: per-response mean (GRPO) vs per-token over group (DAPO, already GRPO-Zero's default) vs constant normalizer (Dr. GRPO; one line in `masked_mean`). — [DAPO](https://arxiv.org/html/2503.14476v2); [Dr. GRPO](https://arxiv.org/html/2503.20783v2); [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)
- Leave-one-out baseline: baseline_i = (sum r - r_i)/(G-1); equivalent to rescaling the mean-baseline advantage by G/(G-1). — [GRPO explainer](https://victordibia.com/explainers/grpo/)
- Batch-level vs group-level normalization (REINFORCE++ / GPG ablation). — [GPG](https://arxiv.org/pdf/2504.02546); [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)
- Dropping zero-variance groups from the backward pass (the "filter" half of DAPO dynamic sampling; 2-GRPO discards agreeing pairs the same way). — [DAPO](https://arxiv.org/html/2503.14476v2); [It Takes Two](https://arxiv.org/html/2510.00977)
- Overlong filtering / soft length penalty: piecewise-linear reward term; GRPO-Zero already has `skip_unfinished_episodes`. — [DAPO](https://arxiv.org/html/2503.14476v2); [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)
- Group size G = 2 contrastive variant (config change plus discard rule). — [It Takes Two](https://arxiv.org/html/2510.00977)
- Completion pruning by |advantage| before backward (CPPO core idea). — [CPPO](https://arxiv.org/abs/2503.22342)
- LGPO gate: stop-gradient mask on sequences whose mean token log-likelihood exceeds tau = -0.15; needs no old-policy log-probs, so it fits a single-update on-policy loop. — [LGPO](https://arxiv.org/html/2611.15404)
- Difficulty reweighting (HA-DW): a running scalar anchor plus an exponential weight on each advantage. — [HA-DW](https://arxiv.org/html/2601.08521)
- Reward-design variants (GRPO-LEAD length-dependent reward, incorrect-answer penalty). — [GRPO-LEAD](https://arxiv.org/abs/2504.09696v1)

**Tier B: moderate (tens to ~150 lines, changes the training loop)**
- Dynamic sampling with refill (keep sampling until the batch is full of mixed groups): changes rollout scheduling and makes per-step compute variable. — [DAPO](https://arxiv.org/html/2503.14476v2)
- Multiple mini-batch updates per rollout batch with stored old log-probs, which is the prerequisite for clip-higher (0.2/0.28), GSPO (sequence ratio, clip 3e-4/4e-4) and CISPO. DAPO uses 16 updates per rollout step; GSPO uses four mini-batches. — [DAPO](https://arxiv.org/html/2503.14476v2); [GSPO](https://arxiv.org/html/2507.18071v2)
- KL penalty to a reference policy: needs a frozen copy of the model (memory doubling for a 3B model) or precomputed reference log-probs; GRPO-Zero removed KL specifically to save memory. — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero); [Dr. GRPO](https://arxiv.org/html/2503.20783v2)
- Replay buffers (POPO; rollout-level prioritized replay with age eviction): buffer plus off-policy correction, so also requires the ratio machinery. — [Prioritized replay](https://arxiv.org/abs/2606.04560); [POPO](https://www.alphaxiv.org/overview/2606.01281)
- LoRA instead of full fine-tuning: GRPO-Zero has no `transformers`/`peft` dependency, so LoRA layers must be hand-written. — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero); [Tina](https://github.com/shangshang-wang/Tina)

**Tier C: major infrastructure / cluster-scale**
- VAPO-style learned critic (extra value model; survey shows a 4-model architecture, 32B base). — [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)
- MoE Routing Replay and anything specific to Qwen3-30B-A3B. — [GSPO](https://arxiv.org/html/2507.18071v2)
- DAPO's full recipe at paper scale: 20,480-token generation cap, prompt batch 512 x G 16 on a 32B model. — [DAPO](https://arxiv.org/html/2503.14476v2)
- Dr. GRPO paper-scale runs: 8 x A100 for about a day each. — [Dr. GRPO](https://arxiv.org/html/2503.20783v2)
- HA-DW paper-scale runs: 8 x A100, prompt batch up to 1,024. — [HA-DW](https://arxiv.org/html/2601.08521)
- LGPO Countdown runs: 2 x H100 with verl and prompt batch 128 (the algorithm itself is Tier A; the paper's scale is not). — [LGPO](https://arxiv.org/html/2611.15404)

### Inferences
- Budget arithmetic: at the $0.44/hr A40 price quoted in the GRPO-Zero README, $50-150 buys roughly 110-340 GPU-hours. If one run takes "a few hours" as the README says, that is on the order of 30-80 runs, enough for about 6-10 configurations at 3-5 seeds each on the 3B model, or far more on a 0.5B-1.5B model. This is an estimate, not a measured figure.
- The cheapest high-information set is the Tier A switches, since they share one rollout pipeline and differ only in the loss. Tier B "multi-update + clipping" is worth one refactor because it unlocks three published methods (clip-higher, GSPO, CISPO) at once.
- Dynamic sampling changes compute per step, so fair comparison requires reporting accuracy against total generated tokens or wall-clock, not against step count.

### Gaps
- No source gave a measured line-count for any change; tiering is my judgment from the equations and the GRPO-Zero README (I did not read GRPO-Zero's source files, only its README).
- GRPO-Zero `config.yaml` defaults (group size, questions per batch, learning rate, max generation length) were not retrieved.

---

## 3. Open questions and disputed findings a small-scale ablation could honestly address

### Takeaway
Several core design choices are actively disputed between papers, usually with one side tested on 7B+ models on math and the other on 1-3B models or different tasks; a careful multi-seed Countdown ablation at 0.5B-3B would add real evidence on std normalization, KL, on-policy collapse, zero-variance waste, and group-size allocation.

### Cited Findings

**(a) Does dividing by group std help or hurt?**
- Hurts (difficulty bias; removing it improved training reward and eval accuracy, 3 runs, Qwen2.5-1.5B). — [Dr. GRPO](https://arxiv.org/html/2503.20783v2)
- Removing it is harmful or unhelpful: on Qwen2.5-1.5B-Instruct tool calling (5 runs), GRPO w/o std got 29.26% avg acc vs 30.18% for GRPO, and **0% correct format vs 76.33%**; authors conclude removal "does not lead to improved convergence or better downstream evaluation performance". Note this is a multi-reward (correctness + format) setting. — [GDPO](https://arxiv.org/html/2601.05242)
- Second-order at 1B scale: Dr. GRPO was nominally highest (0.529/0.544 vs 0.526) but inside seed spread; estimator variants spanned 0.497-0.537 over two seeds. — [1B GSM8K ablations](https://arxiv.org/html/2610.04928)
- Theoretical reframing: for binary rewards the std is the update magnitude; the three methods are settings of one dial. — [arXiv 2607.00152](https://arxiv.org/abs/2607.00152)
- A search snippet reports a 9B-model paper finding normalized GRPO indistinguishable at K=2 and slightly worse at K=4. [snippet; source paper not identified] — [search result cluster incl. arXiv 2611.02404](https://arxiv.org/pdf/2611.02404)
- Tina (LoRA, 1.5B) found GRPO and Dr. GRPO reach similar peaks: 49.45% vs 49.53%. [snippet] — [Tina](https://arxiv.org/pdf/2504.15777)

**(b) Is the KL term needed?**
- Dropped as unnecessary by DAPO and Dr. GRPO, and absent from GRPO-Zero. — [DAPO](https://arxiv.org/html/2503.14476v2); [Dr. GRPO](https://arxiv.org/html/2503.20783v2); [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)
- On Countdown with Qwen2.5-3B, GRPO + KL 0.01 was "noticeably worse" (over-regularization), while GRPO without KL showed entropy collapse. — [ROVER](https://arxiv.org/html/2509.24981)
- On Countdown with Qwen2.5-3B-Instruct, KL = 0.001 did not stop fully on-policy GRPO from collapsing (around step 900); but in a GPG-style objective with no ratio and no clipping, collapse was avoided only with a sufficiently strong KL. — [LGPO](https://arxiv.org/html/2611.15404)
- A large scaling study still uses KL = 0.001 as its default across 63 models. — [Scaling Behaviors](https://arxiv.org/html/2509.25300)

**(c) Does fully on-policy GRPO (GRPO-Zero's setting) collapse late in training?**
- Claimed yes: with one update per batch, clipping never activates and GRPO collapses; run to 800+ steps on Countdown. Seeds not reported. — [LGPO](https://arxiv.org/html/2611.15404)
- At 1B on GSM8K over 80 steps, unclipped off-policy variants lost 3.5-6.3 points vs clipped ones (clip, GSPO about 0.52-0.54 vs 0.463-0.491), i.e. "clipping is essential when training off-policy". — [1B GSM8K ablations](https://arxiv.org/html/2610.04928)

**(d) Length bias**
- GRPO's 1/|o_i| makes incorrect responses grow longer; removing it mainly affects length, less so accuracy. — [Dr. GRPO](https://arxiv.org/html/2503.20783v2)
- DAPO argues the opposite direction of fix (token-level loss so long responses contribute more) and adds explicit overlong punishment; token-level loss alone gave +1 AIME point (41 -> 42). — [DAPO](https://arxiv.org/html/2503.14476v2)
- lambda-GRPO treats the choice as a learnable interpolation with +1.0-1.9% gains at 1.5B-7B. [snippet] — [lambda-GRPO](https://arxiv.org/html/2510.06870v2)

**(e) Are zero-variance groups wasted compute?**
- DAPO's dynamic sampling was its single largest ablation step (42 -> 50 AIME24 on 32B). — [DAPO](https://arxiv.org/html/2503.14476v2)
- Mixed-reward fraction reported at about 34% for a 0.6B model. [snippet] — [Prioritized replay](https://arxiv.org/pdf/2606.04560)
- A hobby Qwen2.5-0.5B arithmetic project saw reward_std fall to about 0.03-0.1 once most groups were unanimous. [snippet, non-peer-reviewed] — [grpo-small-reasoner](https://github.com/voirlabs/grpo-small-reasoner)
- 2-GRPO+RS (resample to replace discarded agreeing pairs) recovers or beats 16-GRPO on DAPO-Math-Sub, where plain 2-GRPO trails by 1.98 (1.5B) and 1.19 (7B) points. — [It Takes Two](https://arxiv.org/html/2510.00977)

**(f) Group size vs number of questions at a fixed rollout budget**
- 2-GRPO retains 97.6% of 16-GRPO performance at 12.5% of rollouts and 21% of training time. — [It Takes Two](https://arxiv.org/html/2510.00977)
- Optimal G shifts with budget: small G better at low compute, large G (up to 32) better at high compute; tested only on 7B, G in {4, 8, 16, 32}. — [Scaling Behaviors](https://arxiv.org/html/2509.25300)
- Community experiment at a fixed 64 completions per step: G=16 x 4 prompts 53.45% vs G=4 x 16 prompts 53.18%, two seeds, within noise. [snippet, non-peer-reviewed] — [nanogrpo](https://github.com/byteB8/nanogrpo)
- Smaller update batches at fixed generation (more updates, more staleness) scored better: 44.2% at batch 32 vs 41.9% at batch 256. [snippet] — [Mu-GRPO](https://arxiv.org/pdf/2605.17570)

**(g) LoRA vs full fine-tuning for RL**
- Tina (arXiv 2504.15777, ICLR 2026): LoRA + GRPO-style RL on DeepSeek-R1-Distill-Qwen-1.5B; claims reasoning scores comparable or superior to fully fine-tuned baselines with far fewer FLOPs; best checkpoint 43.33% AIME24 Pass@1 at about $9 post-training plus evaluation; reproducing all experiments cost about $526. Authors' own accounting, not independently replicated. [snippet + repo] — [Tina paper](https://arxiv.org/pdf/2504.15777); [Tina repo](https://github.com/shangshang-wang/Tina)

**(h) Is the bias in the group baseline itself the problem?**
- HA-DW claims the mean-centered group advantage systematically under-credits hard prompts; gains of +1.4 to +2.9 points, including on LLaMA-3.2-3B-Instruct (25.7 -> 27.1). — [HA-DW](https://arxiv.org/html/2601.08521)
- Competing view: baselines need not be accurate at all, the contrastive structure is what matters. — [It Takes Two](https://arxiv.org/html/2510.00977)

**(i) Prompt/template dominance**
- At 1B, the prompt dominated every estimator choice: zero-shot r1_zero 0.08% base accuracy vs 3-shot 18.27%; under GRPO a question-only prompt reached only 0.089 / 0.013 across two seeds. — [1B GSM8K ablations](https://arxiv.org/html/2610.04928)
- Templates fix starting performance, but RL converges to similar accuracy given a suitable question set. — [Dr. GRPO](https://arxiv.org/html/2503.20783v2)

### Inferences
- The std-normalization dispute may be reconciled by reward structure: Dr. GRPO's evidence is on (near-)binary correctness; GDPO's failure is on a composite reward where a small format component is drowned out without rescaling. GRPO-Zero's Countdown reward is exactly composite (0.1 format + 1.0 answer), so it is a natural testbed, and reporting format-reward and answer-reward curves separately would speak directly to the disagreement.
- The on-policy-collapse claim (c) has no seed count behind it and the opposing default (GRPO-Zero trains fine "for a few hours") is anecdotal. Running GRPO-Zero's single-update loop past ~900 steps over several seeds, with entropy logged, is a cheap replication of a November 2026 result on the same model and task.
- KL evidence on Countdown conflicts in strength (0.01 hurts; 0.001 does not prevent collapse) and comes from different codebases; a beta sweep in one codebase is informative, at the cost of holding a reference model in memory (likely needing a 48 GB card or a <=1.5B model).
- Group-size results at small scale are thin (one hobby repo, two seeds), so a fixed-budget G x N grid on Countdown is a genuine contribution if run with enough seeds to resolve about 2-point differences.

### Gaps
- **bfloat16 weights swallowing small updates:** no paper or blog was found that documents this for GRPO. bf16 appears only as a config detail (OLMo-2 1B setup; HORA). The GRPO-Zero README does not state its dtype. This remains an untested hypothesis in the literature I could find, which makes it an open (and cheap) experiment: compare bf16 weights vs fp32 master weights at lr around 1e-6 to 1e-5, logging the fraction of parameters whose value actually changes per step.
- No published full-FT vs LoRA comparison specifically on Countdown or on Qwen2.5-3B-Instruct was found.
- No source tested leave-one-out vs mean baseline in isolation on a <=3B reasoning task.
- The 9B-model normalization result in finding (a) could not be traced to a specific paper.

---

## 4. Published small-scale ablations (models <= 3B) and what they found

### Takeaway
There are small-scale studies, but none is a clean multi-seed factorial ablation of GRPO design choices on Countdown; the closest (a 1B GSM8K study) concludes estimator choices are second-order relative to the prompt and that two seeds cannot resolve differences of a few points.

### Cited Findings
- **OLMo-2 1B on GSM8K, from-scratch GRPO (arXiv 2610.04928, 4 Oct 2026, single author).** G = 8, 32 questions per step, bf16, vLLM rollouts; 6 x RTX A6000 shared node, about 100 GPU-hours total. Standard run 200 steps: 0.214 -> 0.470 (seed 0), 0.229 -> 0.503 (seed 1). LR: 3e-5 peaked 0.478 then diverged to 0.372; 3e-6 0.454 still climbing; 1e-5 0.526 chosen. Estimator variants (constant-normalized GRPO, Dr. GRPO, RFT, MaxRL) 0.497-0.537. Clipped off-policy variants 0.52-0.54 vs unclipped 0.463-0.491. RL robust to 10% verifier label flips (91-106% of gain retained), not to format-only reward (16-30%). **Did not ablate KL, LoRA, or group size.** Stated limits: two seeds, 80-200 step snapshots, differences under a few points unresolved. — [arXiv 2610.04928](https://arxiv.org/html/2610.04928)
- **Dr. GRPO appendix ablation on Qwen2.5-1.5B (2025).** Four-arm ablation (vanilla, w/o length norm, w/o std norm, both removed), three runs; both removals help; but run on 8 x A100. — [Dr. GRPO](https://arxiv.org/html/2503.20783v2)
- **GDPO on Qwen2.5-Instruct 1.5B and 3B (Jan 2026).** Five runs for tool calling; "GRPO w/o std" arm on 1.5B only (0% format compliance). 100 training steps, 4 rollouts per question, batch 512, max length 1024. — [GDPO](https://arxiv.org/html/2601.05242)
- **2-GRPO on Qwen-1.5B (Oct 2025).** G = 2 vs 16: 33.37 vs 34.31 Mean@32; 2.05 h vs 8.53 h. — [It Takes Two](https://arxiv.org/html/2510.00977)
- **LGPO on Qwen2.5-3B-Instruct Countdown and Qwen2.5-Math-1.5B (Nov 2026).** Decomposes Dr. GRPO into w/o IS-correction and w/o clipping (0.74 / 0.71 / 0.73 final reward at 300 steps); fully on-policy collapse; no seed counts. — [LGPO](https://arxiv.org/html/2611.15404)
- **ROVER on Qwen2.5-3B Countdown (Sep 2025).** Compares GRPO, GRPO + KL, GRPO + clip-higher; entropy trajectories differ sharply (collapse without KL, erratic with clip-higher). — [ROVER](https://arxiv.org/html/2509.24981)
- **Scaling Behaviors (arXiv 2509.25300, Sep 2025; v4 Apr 2026).** Includes Qwen2.5 0.5B/1.5B/3B and Llama-3 1B/3B, three repeats per configuration; holdout test loss for 0.5B base is 0.9419 (i.e. about 6% accuracy on its math set) vs 0.4359 at 72B. Data reuse up to 25x does not hurt at fixed total data; 100x overfits. Math RL gains do not transfer to code/science, and logic can degrade. Group-size ablation only at 7B. — [Scaling Behaviors](https://arxiv.org/html/2509.25300)
- **lambda-GRPO on Qwen2.5-1.5B/3B.** +1.9% / +1.0% over GRPO. [snippet] — [lambda-GRPO](https://arxiv.org/html/2510.06870v2)
- **HA-DW on LLaMA-3.2-3B-Instruct.** GRPO 25.7 -> 27.1. — [HA-DW](https://arxiv.org/html/2601.08521)
- **Tina on DeepSeek-R1-Distill-Qwen-1.5B.** LoRA RL, about $9 best run, $526 for all experiments; GRPO vs Dr. GRPO peaks 49.45% vs 49.53%. [snippet] — [Tina](https://arxiv.org/pdf/2504.15777)
- **Qwen2.5-Coder 0.5B (arXiv 2506.11027, Jun 2025).** A 0.5B model was "initially not able to learn in zero-shot settings with a 0.00 accuracy". [snippet] — [From Reasoning to Code](https://arxiv.org/html/2506.11027v3)
- **Rollout replay at 0.6B.** About 34% of fresh groups have mixed rewards. [snippet] — [Prioritized replay](https://arxiv.org/pdf/2606.04560)
- **Base-model vs RL contributions (arXiv 2612.00364, Dec 2026).** Includes Qwen2.5-3B on Countdown; reports GRPO's KL from init is 11-19x larger per unit squared weight-norm change than rejection-sampling fine-tuning. [snippet] — [arXiv 2612.00364](https://arxiv.org/pdf/2612.00364)
- **Community repos (non-peer-reviewed):** nanogrpo (fixed-budget G comparison, 2 seeds); voirlabs/grpo-small-reasoner (Qwen2.5-0.5B + LoRA + TRL on CPU; reward_std collapse); zirui2333/qwen-0.5b-arithmetic-grpo (lists a beta 0 vs 0.04 KL ablation, results not seen); eigendash/cppo-mlx (toy CPPO replication). [snippets] — [nanogrpo](https://github.com/byteB8/nanogrpo); [grpo-small-reasoner](https://github.com/voirlabs/grpo-small-reasoner); [qwen-0.5b-arithmetic-grpo](https://github.com/zirui2333/qwen-0.5b-arithmetic-grpo); [cppo-mlx](https://github.com/eigendash/cppo-mlx)

### Inferences
- What is already reasonably answered at small scale: G = 2 is nearly as good as G = 16 per unit compute (1.5B); clipping matters once training is off-policy (1B); the prompt/format can dominate everything (1B); sub-1B models may get almost no reward signal zero-shot.
- What is not answered: std normalization at <=3B on a composite reward with adequate seeds; KL sweep in a single codebase; LoRA vs full FT on Countdown; dtype effects; leave-one-out baseline; whether single-update on-policy training collapses reproducibly; interaction effects (no paper found runs a factorial design).
- Countdown with Qwen2.5-3B(-Instruct) is now a recurring small benchmark (TinyZero, GRPO-Zero, ROVER, LGPO, premature-confidence paper, 2612.00364), so results from a fork are directly comparable to at least four papers' setups.
- Expected effect sizes for estimator tweaks are about 1-3 points, and the 1B study could not resolve those with two seeds, so the design must budget for seeds before breadth.

### Gaps
- No published GRPO ablation on a 0.5B model that covers std normalization and KL together was found (search explicitly came up empty).
- ROVER's numeric Countdown table and appendix hyperparameters (group size, steps, hardware, seeds) were in truncated text and not retrieved.
- "What Broke & Why: Practical Lessons from RL Post-Training" (arXiv 2611.10844, 7 Nov 2026, 648-page book by Luv Verma) covers GRPO, training stability, debugging, reproducibility and hardware, and likely contains relevant small-scale lessons, but only its abstract was read. — [arXiv 2611.10844](https://arxiv.org/abs/2611.10844)
- Community repo results were seen only as snippets and are not peer-reviewed.

---

## 5. Recommended evaluation practices

### Takeaway
The main methodological critique of 2025 RL-for-reasoning work is that reported gains shrink or vanish under multi-seed, standardized evaluation; the recommended practice is many seeds, mean plus standard deviation, paired per-problem significance tests, larger held-out test sets, fixed decoding settings, and stated compute.

### Cited Findings
- **"A Sober Look at Progress in Language Model Reasoning" (arXiv 2504.07086, Apr 2025).** Most RL approaches yield only modest improvements, far below prior claims, and are prone to overfitting, especially on small benchmarks such as AIME'24 (30 questions), where one question moves the score substantially. — [Sober Look](https://arxiv.org/abs/2504.07086)
- Recommends at least ten random seeds on small benchmarks, reporting mean and standard deviation; the authors call 30 seeds optimal for variance stabilization and use 10 as a compromise. — [Sober Look, full text](https://arxiv.org/html/2504.07086v2)
- Statistical test used: average per-problem accuracy across seeds, align per-problem between the RL model and its own baseline, one-sided paired test. — [Sober Look, full text](https://arxiv.org/html/2504.07086v2)
- Other sensitivities flagged: decoding parameters (temperature, top-p), prompt formatting, and hardware/software stack; up to 8% variation attributed to different clusters and evaluation frameworks even after averaging seeds. [secondary summary] — [Moonlight review of Sober Look](https://www.themoonlight.io/en/review/a-sober-look-at-progress-in-language-model-reasoning-pitfalls-and-paths-to-reproducibility)
- Several RL-trained 1.5B models (DeepScaleR-1.5B, FastCuRL-1.5B) were reported to underperform their DeepSeek-R1-Distill-1.5B baseline in Pass@k; others (L1, OpenRS, STILL-3, Light-R1) showed no significant gain. [secondary summary] — [Sober Look, full text](https://arxiv.org/html/2504.07086v2)
- Practices visible in the stronger papers: DAPO reports avg@32 at temperature 1.0, top-p 0.7; GSPO averages Pass@1 over 32 samplings; Dr. GRPO uses three independent runs; GDPO averages five runs; Scaling Behaviors repeats every configuration three times; It Takes Two reports Mean@32 and wall-clock hours. — [DAPO](https://arxiv.org/html/2503.14476v2); [GSPO](https://arxiv.org/html/2507.18071v2); [Dr. GRPO](https://arxiv.org/html/2503.20783v2); [GDPO](https://arxiv.org/html/2601.05242); [Scaling Behaviors](https://arxiv.org/html/2509.25300); [It Takes Two](https://arxiv.org/html/2510.00977)
- Honest-limitations template from a small-scale paper: held-out validation split (1,024) separate from test (1,319); explicit statement that two seeds cannot resolve differences under a few points; short runs called "snapshots, not converged values"; GPU-hours reported (about 100). — [1B GSM8K ablations](https://arxiv.org/html/2610.04928)
- Counter-example: a Nov 2026 paper making a stability claim on Countdown reports no seed count or variance. — [LGPO](https://arxiv.org/html/2611.15404)
- Countdown test set used in prior work: 1,024 held-out problems (TinyZero dataset). — [ROVER](https://arxiv.org/html/2509.24981)
- Compute and cost reporting precedent: Tina reports dollar cost per run ($9) and for the whole paper ($526); the GRPO Family survey warns methods are not comparable because data and hyperparameters differ. — [Tina repo](https://github.com/shangshang-wang/Tina); [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)
- Diversity/entropy as a co-metric: ROVER and LGPO both track policy entropy, and ROVER counts distinct correct solutions (17 vs 3), since reward curves alone hide entropy collapse. — [ROVER](https://arxiv.org/html/2509.24981); [LGPO](https://arxiv.org/html/2611.15404)

### Inferences
- With a 1,024-problem test set, the binomial standard error near 50% accuracy is about 1.6 points per evaluation, so single-run differences below roughly 3-4 points are not distinguishable from sampling noise; seed-to-seed training variance comes on top. (My calculation, not from a source.)
- A defensible small-budget protocol, assembled from the above: fixed held-out Countdown test set never used for model selection; >= 3 training seeds per arm (5 where the claim is a <3-point difference); greedy plus sampled evaluation with stated temperature; mean and std or bootstrap CI across seeds; paired per-problem comparison against the baseline arm; compare at equal generated-token or GPU-hour budgets, not equal steps; log entropy, response length, fraction of zero-variance groups, and format vs answer reward separately; report GPU model, hours, and dollars.
- Evaluating the untrained base model with the identical prompt and decoding settings is essential, given the 1B study's finding that prompt choice alone moves accuracy from 0.08% to 18.27%.

### Gaps
- "Incorrect Baseline Evaluations Call into Question Recent LLM-RL Claims" (recalled as arXiv 2507.10616, 2025) is relevant to under-reported baselines, but the search did not surface it and it is unverified this session.
- No authoritative post from Lilian Weng, Nathan Lambert, or Hugging Face specifically on GRPO evaluation practice was retrieved; Sebastian Raschka's "The State of Reinforcement Learning for LLM Reasoning" appeared in results but was not read. — [Raschka article](https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training)
- No source prescribes a specific confidence-interval method for RL-for-reasoning; the paired one-sided test in the Sober Look paper is the only concrete procedure found.
- Papers with Code was not consulted.

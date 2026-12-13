# Designing, running and reporting a small multi-seed ablation of advantage std-normalisation in GRPO (ThinkForge, state as of 13 December 2026)

Verification labels used on every claim:

- **[FT]** full-text HTML of the paper/page was fetched this session. Note: the fetch tool returns a machine extraction, not raw text, so numbers were not eyeballed in the original; figures were not seen at all.
- **[ABS]** abstract page only.
- **[SNIP]** search-result snippet only. Treat as unverified.
- **[CODE]** read directly in the ThinkForge source (`C:\Users\anilk\Downloads\ThinkForge\thinkForge.py`, `train.py`, `countdown_task.py`, `config.yaml`, `optimizer.py`).
- **[COMP]** computed this session (script: `C:\Users\anilk\AppData\Local\Temp\claude\s\202468151763\scratchpad\calc.py`, stdlib + scipy).
- **[INF]** my inference from the above.
- **[MEM]** recalled from memory; the page was not re-read this session. Treat as unverified until checked.

Nothing was trained or timed. No file in the repo was modified other than this note.

Three corrections to the brief, found while researching:

1. arXiv 2610.04928 is not a dedicated std-normalisation ablation. It has no "no-std" arm; the closest is `dr_grpo`, and it uses 2 seeds, 80 steps [FT].
2. The "70-86 s/step" figure is not reported by anyone. It is derived by dividing total wall time by step count in GRPO-Zero issue #7 (about 4 days / 4,900 steps, GPU unstated; 12 days / about 12,000 steps on an RTX 4090) [FT]. It is not a measurement on a 48 GB card.
3. LGPO (arXiv 2611.15404) uses verl, not GRPO-Zero, and its text gives no accuracy-at-step numbers for Countdown; curves are in figures only [FT, first 100k characters of the page].

## 1. What the competing positions claim about dividing by the group std; zero-variance maths; interaction with clipping and effective learning rate

### Takeaway
The literature is split and thin: Dr. GRPO says the std division biases toward too-easy/too-hard questions and removes it; GDPO reports that removing it left the format reward unlearned (0% correct format); a theory paper says the division is a useful adaptive step size; and the only small-scale replication found calls the differences seed noise. In ThinkForge specifically, zero-variance groups get exactly zero advantage in both arms, so the real difference is how non-silent groups are weighted, and above all that the std arm inflates format-only reward differences to the same size as correctness differences.

### Cited Findings

Dr. GRPO (Liu et al., "Understanding R1-Zero-Like Training: A Critical Perspective", arXiv 2503.20783v2)
- Dr. GRPO removes two terms from GRPO: the per-response 1/|o_i| length factor and the division by group std. The advantage becomes reward minus group mean. [FT] — [arXiv HTML](https://arxiv.org/html/2503.20783v2)
- Stated std argument ("question-level difficulty bias"): questions with lower std (too easy or too hard) receive higher weight. Stated length argument: dividing by |o_i| gives short correct answers bigger updates and penalises long incorrect answers less. [FT] — [arXiv HTML](https://arxiv.org/html/2503.20783v2)
- Settings (Appendix G as extracted): 8 responses per question, max 3,000 tokens, temperature 1.0, AdamW betas (0.9, 0.95), weight decay 0, gradient clipping 1.0, constant LR 1e-6, one inner epoch, clip 0.2, KL coefficient 0. Dr. GRPO runs use Qwen2.5-1.5B base on MATH with the Oat framework. Final recipe: Qwen2.5-Math-7B, about 27 hours on 8 x A100. Batch size and step count were not found in the extracted text. [FT] — [arXiv HTML](https://arxiv.org/html/2503.20783v2)
- Seeds: three independent runs for GRPO vs Dr. GRPO (Fig. 9, mean and std). [FT] — [arXiv HTML](https://arxiv.org/html/2503.20783v2)
- Appendix C compares Dr. GRPO, GRPO without length normalisation, GRPO without std normalisation and vanilla GRPO. No numbers are given in the text (Fig. 8 only). The paper concludes that removing either bias term improves learning and that the length term has the bigger effect on response length. Effect size for std alone: not available as a number. [FT] — [arXiv HTML](https://arxiv.org/html/2503.20783v2)
- No discussion of rescaling the learning rate or advantage when std is removed. Only a code comment that other normalisation constants "also work with differences in gradient norm". [FT] — [arXiv HTML](https://arxiv.org/html/2503.20783v2); code: [sail-sg/understand-r1-zero](https://github.com/sail-sg/understand-r1-zero) (repo not read)

GDPO (Liu et al., arXiv 2601.05242, 8 Jan 2026)
- Main claim is about multi-reward collapse: GRPO sums rewards and then normalises, so different reward combinations map to identical advantages. GDPO normalises each reward within the group, sums, then applies batch-wise normalisation. [FT] — [arXiv HTML](https://arxiv.org/html/2601.05242v1)
- Std ablation (tool calling only): Qwen2.5-Instruct-1.5B, ToolRL data (2k ToolACE, 1k Hammer, 1k xLAM), 4 rollouts, LR 1e-6, about 100 steps, five runs averaged, BFCL-v3. Average accuracy: GRPO 30.18%, GRPO w/o std 29.26%, GDPO 32.81%. Correct-format rate: GRPO 76.33%, **GRPO w/o std 0%**, GDPO 80.66%. The paper concludes removing std can destabilise training. [FT] — [arXiv HTML](https://arxiv.org/html/2601.05242v1)
- Curves are reported as median and IQR over five runs; seed values are not described. Without the batch-wise normalisation step, GDPO runs occasionally fail to converge (Appendix A). [FT] — [arXiv HTML](https://arxiv.org/html/2601.05242v1)

1B GSM8K study (Yi Hou, "Prompt Dominance and Asymmetric Verifier Costs", arXiv 2610.04928, 4 Oct 2026)
- Model OLMo-2-0425-1B, from-scratch GRPO, GSM8K, 32 questions x 8 answers, constant LR 1e-5 for every arm (not rescaled), grad clipping 1.0, test set 1,319 questions, seeds 0 and 1, variants trained 80 steps. [FT] — [arXiv HTML](https://arxiv.org/html/2610.04928v1)
- Arms: standard GRPO; `grpo_constant` (constant instead of length normalisation); `dr_grpo` (additionally drops std); `rft`; `maxrl`. The isolated std effect is `grpo_constant` vs `dr_grpo`, whose per-seed values are in Fig. 4 only. [FT] — [arXiv HTML](https://arxiv.org/html/2610.04928v1)
- Results: two-seed means of all variants span 0.040 (0.497 to 0.537). `dr_grpo` 0.529 and 0.544; standard run at 80 steps 0.526 (seed 0). Dr. GRPO is ahead of standard on both seeds by 0.003 and 0.018, while two seeds of one variant differ by 0.002 to 0.018. The author's wording: the variants "sit within seed noise". No statistical test. Unpaired error bar on 1,319 questions is quoted as about +/-1.1 points. [FT] — [arXiv HTML](https://arxiv.org/html/2610.04928v1)
- Conflict: a search snippet said standard GRPO was "slightly above" on both seeds; the full text says Dr. GRPO was ahead. I follow the full text. [SNIP vs FT] — [search hit](https://arxiv.org/pdf/2610.04928)
- The paper argues Adam's update is invariant to global gradient rescaling (used for its verifier-noise argument, not for the estimator ablation). [FT] — [arXiv HTML](https://arxiv.org/html/2610.04928v1)
- Signal-carrying counts in the standard run: 184 then 144 (seed 0), 112 then 168 (seed 1), "of 256". With 32 groups per step this must be responses, not groups; the extraction said groups. Unresolved. [FT, internally inconsistent] — [arXiv HTML](https://arxiv.org/html/2610.04928v1)

Other 2025-2026 work
- "Why GRPO Needs Normalization" (Ge et al., arXiv 2601.23135): per-prompt std normalisation acts as an adaptive gradient with a better convergence rate than unnormalised REINFORCE. On GSM8K/MATH, per-prompt normalisation beats unnormalised and globally normalised baselines at 1.5B (in a middle phase when per-prompt variances are heterogeneous); at 7B the schemes are statistically indistinguishable. [ABS] — [arXiv abs](https://arxiv.org/abs/2601.23135)
- "The Group-Standard-Deviation Identity" (Bay and Yearick, arXiv 2607.00152): for binary rewards with k of G correct, sigma = sqrt(k(G-k))/G; GRPO divides by sigma, Dr. GRPO does not, DAPO discards sigma = 0 groups. Silent-group probability is p^G + (1-p)^G. Evidence is a 1-D Bernoulli-logit simulation (6,000 prompts, 150 steps, G = 8) and a static analysis of Big-Math, not LLM training: GRPO puts 17.0% of gradient mass on extreme prompts vs 14.3% for Dr. GRPO; hardest quartile reaches 0.99 solve rate under GRPO vs 0.88 under Dr. GRPO. Seeds not reported. [FT] — [arXiv HTML](https://arxiv.org/html/2607.00152)
- LGPO (arXiv 2611.15404) reports a Dr. GRPO run on Countdown with Qwen2.5-3B-Instruct in verl: final reward 0.74 after 300 steps. No seeds or error bars. [FT, partial] — [arXiv HTML](https://arxiv.org/html/2611.15404)
- Snippet-only, unverified: REINFORCE++ (2501.03262) replaces local with global batch normalisation because near-zero local std inflates advantages; 2609.19164 proposes a max-based denominator; 2609.33126 covers saturated (zero-variance) groups; 2611.02404 found normalisation made no difference at K = 2 and was slightly worse at K = 4. [SNIP] — [2501.03262](https://arxiv.org/pdf/2501.03262v9), [2609.19164](https://www.alphaxiv.org/abs/2609.19164.md), [2609.33126](https://arxiv.org/pdf/2609.33126), [2611.02404](https://arxiv.org/pdf/2611.02404)

ThinkForge code facts
- `normalize_rewards_per_group` uses `np.std` (population std, ddof = 0) and `(r - mean) / (std + 1e-4)`. [CODE] — `thinkForge.py` lines 119-133
- The loss is `sum(log_prob x advantage over generated tokens) / total generated tokens in the batch`. There is no per-response 1/|o_i| factor. [CODE] — `thinkForge.py` lines 157, 209-211
- Reward levels: format reward is one of 0, 0.1, 0.5, 0.6, 1.0, weighted by 0.1, plus answer reward 0 or 1. [CODE] — `countdown_task.py` lines 85-173
- Optimiser is stock `torch.optim.AdamW` when `memory_efficient_adamw: false` (eps 1e-8 default). [CODE] — `optimizer.py`, `config.yaml`

Zero-variance and scale arithmetic
- With all rewards equal: numerator is 0 and std is 0, so with epsilon the advantage is 0 / 1e-4 = 0. Without epsilon it is 0/0 = NaN, which would make the whole batch loss NaN. With mean-centring only it is exactly 0. So a silent group contributes zero gradient in both arms. [COMP/INF]
- Silent-group probability for G = 8 at per-sample success p: 0.66 (p = 0.05), 0.43 (0.1), 0.17 (0.2), 0.06 (0.3), 0.008 (0.5), 0.06 (0.7), 0.17 (0.8), 0.43 (0.9). This is for a binary reward; ThinkForge's format term makes true silence rarer. [COMP]
- Binary reward, G = 8: sigma is 0.331 (k = 1 or 7), 0.433 (k = 2 or 6), 0.484 (k = 3 or 5), 0.500 (k = 4). Std-normalised advantage of the lone correct answer at k = 1 is +2.65 (others -0.38); mean-centred only it is +0.875 (others -0.125). [COMP]
- Format-only group (seven answers with reward 0.10, one with 0.06, nobody correct): with std the advantages are +0.375 and -2.63; without std they are +0.005 and -0.035. [COMP]
- The epsilon 1e-4 is nearly inert here: the smallest non-zero reward gap is 0.01, so the smallest non-zero group std is about 0.0033, where epsilon shrinks advantages by about 3%. [COMP]

### Inferences
- ThinkForge already lacks the per-response length term, so the "no std" arm is effectively the Dr. GRPO estimator, and the ablation is "GRPO-Zero estimator vs Dr. GRPO estimator". The PPO clip objective is absent, but with one on-policy update per batch the ratio is 1 anyway. [INF from CODE]
- The most important mechanism for this codebase is reward-component weighting. With std, a group whose only variation is format produces advantages as large as a group with correctness variation. Without std, format-only signals are roughly 25 to 175 times smaller than correctness signals (0.005-0.035 vs 0.125-0.875). This predicts slower format learning without std and matches GDPO's 0% correct-format result, though GDPO used a different task, model and trainer. [INF from COMP + FT]
- Removing std is not a uniform rescale. It multiplies each group's contribution by its sigma (0.33-0.5 for correctness groups, about 0.003-0.04 for format-only groups). Adam removes a uniform scale but not this reweighting. [INF]
- Clipping interaction: `clip_grad_norm_` runs before Adam. If the std arm is clipped on most steps, Adam sees unit-norm gradients every step; if the no-std arm is mostly below 1.0, Adam sees varying norms. The arms can therefore be in different clipping regimes even at the same LR. Whether this happens is unknown until the pre-clip norm is logged. [INF]
- Adam's epsilon should not bite: a gradient of norm 1 spread over about 3.1e9 parameters has RMS about 1.8e-5 per element, far above 1e-8, and stays above it after a 30x shrink. [COMP/INF]
- Silent groups still add their tokens to the loss denominator in ThinkForge, diluting the gradient scale equally in both arms. [INF from CODE]

### Gaps
- Dr. GRPO's std-only effect size (Fig. 8) and its batch size and step count were not recoverable from text.
- Per-seed values for `grpo_constant` vs `dr_grpo` in 2610.04928 are figure-only.
- 2601.23135 was read as abstract only: group size, seeds and effect sizes are unknown.
- No paper found measures the std effect on Countdown with Qwen2.5-3B in a GRPO-Zero-style trainer. The student's experiment is not a replication of an existing number.
- Typical pre-clip gradient norms in GRPO-Zero are not published anywhere I found, so the clipping regime is unknown.
- DAPO's dynamic sampling details (arXiv 2503.14476) are from memory only. [MEM]

## 2. Making the "no std" arm comparable; third arm

### Takeaway
Every paper found keeps the learning rate fixed and simply deletes the division, so the same-LR arm is the comparison that matches the literature and should be the primary one. A scale-matched third arm (mean-centred, divided by one batch-level number) is the most informative addition because it separates "per-group reweighting" from "overall advantage scale"; a "drop zero-variance groups" arm is nearly a no-op in this code.

### Cited Findings
- Dr. GRPO: no LR or advantage rescaling is described for the no-std variants. [FT] — [arXiv HTML](https://arxiv.org/html/2503.20783v2)
- 2610.04928: LR 1e-5 held equal across estimator arms. [FT] — [arXiv HTML](https://arxiv.org/html/2610.04928v1)
- GDPO: the w/o-std ablation is presented under the same configuration (LR 1e-6); no rescaling is mentioned. [FT] — [arXiv HTML](https://arxiv.org/html/2601.05242v1)
- 2601.23135 includes a "globally normalised" baseline alongside unnormalised and per-prompt normalised. [ABS] — [arXiv abs](https://arxiv.org/abs/2601.23135)
- GDPO applies batch-wise normalisation after summing and reports it helps stability. [FT] — [arXiv HTML](https://arxiv.org/html/2601.05242v1)
- 2607.00152 states only that a constant factor (G/(G-1) between mean-centring and leave-one-out) is something "a learning rate absorbs"; it gives no comparability recipe. [FT] — [arXiv HTML](https://arxiv.org/html/2607.00152)

### Inferences
- Recommended arms:
  - **A `std`** (baseline, unchanged code).
  - **B `center`**: `r - group_mean`, same LR, same clipping. This is the change as published.
  - **C `center_batch`** (only if budget allows): `(r - group_mean) / RMS`, where RMS is taken over the centred advantages of non-silent episodes in the whole rollout batch. In arm A every non-silent group has mean-square advantage of about 1, so C matches A's per-step advantage scale and differs from A only in between-group weighting. [INF]
- Do not tune the LR for one arm only. If there is money for an LR sweep, sweep both arms over the same grid and state it. Tuning one arm is the classic unfair-baseline error. [INF; consistent with Henderson et al., MEM]
- A "drop zero-variance groups" arm is low value here: those groups already have zero advantage, so dropping them only changes the token-count denominator, a per-step scale that Adam largely absorbs. It would only be a real intervention with DAPO-style resampling to refill the batch, which costs extra rollouts. [INF from CODE]
- Reference snippet (for the student's own branch; not applied to the repo):

```python
def group_advantages(episodes, mode="std", eps=1e-4):
    """mode: 'std' (baseline) | 'center' | 'center_batch'."""
    groups = defaultdict(list)
    for ep in episodes:
        groups[tuple(ep.prefix)].append(ep)
    out, adv, stats = [], [], []
    for group in groups.values():
        r = np.array([ep.reward for ep in group], dtype=np.float64)
        centred, sd = r - r.mean(), r.std()          # population std, as upstream
        a = centred / (sd + eps) if mode == "std" else centred
        stats.append(sd)
        out.extend(group); adv.extend(a.tolist())
    adv = np.array(adv)
    if mode == "center_batch":
        live = np.abs(adv) > 0
        rms = np.sqrt(np.mean(adv[live] ** 2)) if live.any() else 1.0
        adv = adv / (rms + eps)
    out = [dataclasses.replace(ep, reward=float(a)) for ep, a in zip(out, adv)]
    return out, np.array(stats)   # group stds for logging
```

- Check before spending money: with `mode="std"` the new function must reproduce upstream advantages exactly on a saved batch of rewards (unit test). [INF]

### Gaps
- No source prescribes a gradient-magnitude-matched comparison for this ablation; arm C is my design, not an established protocol.
- Whether the papers silently retuned anything is unknown; I only know no retuning is described.

## 3. Seeding and reproducibility for the comparison

### Takeaway
Seed everything explicitly, separate the data-order seed from the sampling seed, and use the same seed list in every arm; but expect bit-identical arms only at step 1, because the first differing update changes every later rollout. Treat "seed" as a block, not as a guarantee of tight pairing.

### Cited Findings
- Only `torch.random.manual_seed(config["training"]["random_seed"])` is called. [CODE] — `train.py` line 69
- The training `DataLoader` gets `torch.Generator(device=device)` with no `manual_seed` call. [CODE] — `train.py` lines 84-91
- `evaluate()` builds another unseeded generator, passes it to a non-shuffling DataLoader (so it does nothing), and `rollout` samples with `torch.multinomial(probs, 1)` from the global RNG. Evaluation therefore samples at temperature 1 and advances the global RNG used by training. [CODE] — `train.py` lines 22-53; `thinkForge.py` lines 63-64
- Evaluation uses the last `test_size` rows (128), `max_gen_len * 2` tokens, one answer per question. [CODE] — `train.py` lines 22-53; `countdown_task.py` lines 36-40; `config.yaml`
- Run directories are named by wall-clock timestamp only; the config and seed are not written into the log directory. [CODE] — `train.py` lines 74-75
- The working folder is not a git repository (environment report for this session). [observed]
- PyTorch's reproducibility notes say fully reproducible results are not guaranteed across releases, commits or platforms, and may differ between CPU and GPU even with identical seeds; they recommend seeding Python, NumPy and torch, `torch.backends.cudnn.benchmark = False`, `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and a seeded `generator` plus `worker_init_fn` for DataLoaders. [MEM; the fetch returned only a redirect] — [PyTorch randomness notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- "A Sober Look" measured swings of up to 8% (OpenRS-1.5B) and 6% (R1-Distill-7B) on AIME'24 for the same model across compute clusters, and 19.3% to 23.0% across repeated runs on one cluster. [FT, first 100k characters] — [arXiv HTML](https://arxiv.org/html/2504.07086)

### Inferences
- An unseeded `torch.Generator` starts from a fixed default seed, so the question order is probably identical in every run regardless of `random_seed`. If true, "3 seeds" upstream means 3 sampling streams over one question order. Verify by printing the first batch's targets under two seeds. [INF/MEM, not verified: torch is not installed on this machine]
- Recommended: two seeds in the config. `data_seed` (fixed across arms and, by choice, across seeds or equal to the seed) drives the DataLoader generator; `seed` drives Python, NumPy and torch. Record both. [INF]
- Sanity check that is nearly free: with the same seed, arm A and arm B must log identical step-1 raw rewards, response lengths and text, because step-1 rollouts happen before any update. If they differ, something other than the advantage formula changed. [INF from CODE]
- Common random numbers help only until the policies diverge (after the first update). Do not expect paired seeds to cancel much variance at step 300. Still use the same seed list in both arms: it costs nothing and removes question order as a confound. [INF]
- Make evaluation independent of training randomness: use a dedicated `torch.Generator` for eval, or greedy decoding, and restore nothing from it into training. Otherwise changing the eval interval changes the training trajectory. [INF from CODE]
- Run every run on the same GPU model, driver, PyTorch version and dtype (bf16), and record them. Do not mix a $0.33/h card and a $1.86/h card within the comparison. [INF from Sober Look]
- Full determinism flags can slow training and are not needed for an honest comparison; statistical replication across seeds is the goal. State which flags were used. [INF]
- Snippet:

```python
def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False

data_gen = torch.Generator(device=device); data_gen.manual_seed(cfg["data_seed"])
eval_gen = torch.Generator(device=device); eval_gen.manual_seed(10_000 + cfg["seed"])
# pass eval_gen into torch.multinomial(..., generator=eval_gen) inside eval rollouts
```

### Gaps
- Default-seed behaviour of a CUDA `torch.Generator` and of `RandomSampler` under `torch.set_default_device("cuda")` was not tested.
- Whether batched bf16 generation is run-to-run deterministic on the rented GPU is unknown; test by running 3 steps twice.

## 4. Equal-compute comparison and choosing run length

### Takeaway
Fix the number of optimiser steps (equal questions and equal updates) as the pre-declared budget, and report generated tokens and GPU-hours beside it, because arms that change response length will differ in cost. Published Countdown curves are still climbing at 200-500 steps, so a 200-300 step study measures early learning speed, not final quality, and must say so.

### Cited Findings
- GRPO-Zero contributor: about 500 steps usually reaches roughly 60% eval accuracy. A user reports 0.72 at step 4,900 after about 4 days. Another reports mean reward about 0.7 by step 2,000 on a 4090 and no gain through step 12,000. [FT] — [GRPO-Zero issue #7](https://github.com/policy-gradient/GRPO-Zero/issues/7)
- Mini-R1 (Qwen2.5-3B-Instruct, Countdown, TRL, 4 x H100, LR 5e-7, 8 generations, 1,024 completion tokens): format learned by about 50 steps; about 25% success at 100 steps; about 40% at 200; about 50% at 450. An earlier LR 1e-6 / beta 0.04 run became unstable after about 150 steps. [FT] — [philschmid.de](https://www.philschmid.de/mini-deepseek-r1)
- nano-aha-moment README: 3B model, about 60% accuracy on Countdown; no iteration count, time or curve given. [FT] — [McGill-NLP/nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment)
- LGPO: Countdown with Qwen2.5-3B-Instruct, 128 prompts x 8, LR 1e-6, runs of 300, 500 and 800 steps; some unclipped variants collapse within 100-180 steps; one run crashes near step 900. No per-step accuracies in text; seeds not stated. [FT, partial] — [arXiv HTML](https://arxiv.org/html/2611.15404)
- 2610.04928 compares variants at 80 steps and says this is a regime where every variant is still moving. [FT] — [arXiv HTML](https://arxiv.org/html/2610.04928v1)
- Dr. GRPO uses response length as a headline outcome (GRPO's incorrect responses grow longer), so arms can differ in tokens per step. [FT] — [arXiv HTML](https://arxiv.org/html/2503.20783v2)
- ThinkForge eval: 128 problems every 10 steps. [CODE] — `config.yaml`, `train.py`

### Inferences
- Fixed steps is the right primary budget: both arms see the same questions in the same order and make the same number of updates. Fixed tokens or fixed GPU-hours would give the shorter-response arm more updates and break the pairing. Report cumulative generated tokens and wall-clock per run so a reader can re-plot accuracy against tokens. [INF]
- The three sources disagree on level at about 500 steps (about 50% Mini-R1 vs about 60% GRPO-Zero), with different trainers, learning rates and eval sets. Use them for curve shape only: steep to about 200, slower after, still rising at 500. [INF]
- Run length: 300 steps is the smallest length at which the curve has left the format-learning phase by a wide margin; 500 is better if affordable. Decide before running and do not extend one arm. [INF]
- Early-stopping pitfalls: choosing the best checkpoint per run on the test set is selection on noise (128 problems gives a +/-8.5 point 95% half-width at 60%); stopping when one arm "is ahead" is optional stopping; comparing arms at different steps is not a comparison. Report the full curve for every run and the value at the pre-declared final step. [COMP for the half-width; INF]
- Collapse is a legitimate outcome. Do not discard or restart a collapsed run; report it. [INF from LGPO, Mini-R1]

### Gaps
- No published accuracy at exactly 100/200/300/500 steps for GRPO-Zero itself; only the "about 60% at about 500" remark.
- The remaining 10.8k characters of the LGPO page were not read.
- Whether response length differs between arms in ThinkForge is unknown until measured.

## 5. What to log per step and per evaluation; which diagnostics the papers found useful

### Takeaway
Log raw (pre-normalisation) rewards split into answer and format, group-level variance categories, the pre-clip gradient norm and a clipped flag, length and truncation, entropy, tokens and time. The diagnostics that actually decided conclusions in the cited papers were per-reward curves (GDPO), response length by correctness (Dr. GRPO), silent/signal-carrying group counts (2607.00152, 2610.04928) and entropy/KL for collapse (LGPO).

### Cited Findings
- Already logged: loss, mean and std of reward, train success rate, format reward, grad norm, duration, finished count, LR, mean response length, entropy, eval success rate, and every episode's text. [CODE] — `train.py` lines 137-182
- The logged `loss` is the last micro-batch's value only. [CODE] — `thinkForge.py` lines 212-222
- `update_policy` normalises a copy, so `episode.reward` logged in `train.py` is the raw reward (good); the normalised advantages are never logged. [CODE] — `thinkForge.py` line 153; `train.py` line 138
- Text for all 256 episodes is written to TensorBoard every step. [CODE] — `train.py` lines 179-182
- GDPO: the format-reward curve, not accuracy, exposed the w/o-std failure (0% correct format at similar correctness). [FT] — [arXiv HTML](https://arxiv.org/html/2601.05242v1)
- Dr. GRPO: plots training reward against response length, length of incorrect responses, and length by category (unformatted, correct, incorrect). [FT] — [arXiv HTML](https://arxiv.org/html/2503.20783v2)
- 2610.04928: logs greedy and sampled validation every 10 steps, token entropy, mean response length, format compliance, boxed-answer rate; reports the count of signal-carrying samples as "meaningfully smaller and not fixed". [FT] — [arXiv HTML](https://arxiv.org/html/2610.04928v1)
- 2607.00152: silent-group fraction tracks p^G + (1-p)^G; share of gradient mass on extreme-difficulty prompts is the quantity that separates GRPO from Dr. GRPO. [FT] — [arXiv HTML](https://arxiv.org/html/2607.00152)
- LGPO: reports KL divergence and entropy alongside reward to show collapse. [FT, partial] — [arXiv HTML](https://arxiv.org/html/2611.15404)
- 2601.23135: gains from normalisation appear when per-prompt variances are heterogeneous. [ABS] — [arXiv abs](https://arxiv.org/abs/2601.23135)

### Inferences
- `clip_grad_norm_` returns the total norm before clipping, so the existing `grad_norm` scalar is already the pre-clip norm; add `clipped = grad_norm > max_grad_norm`. [MEM for the API behaviour; verify in the PyTorch docs]
- Per-step log list (one JSONL row per step):
  - Rewards (raw): mean answer reward, mean format reward, fraction with exact format (format reward = 1.0), fraction with an answer block.
  - Groups: fraction silent (raw std = 0); fraction with at least one correct; fraction all correct; fraction "format-only" (std > 0 but all answer rewards equal); histogram of k (number correct per group, 0-8); mean and spread of group std.
  - Advantages (after the arm's transform): mean |A|, RMS, max |A|, fraction exactly 0.
  - Length: mean, median, p90, max of generated tokens; mean length of correct vs incorrect; fraction unfinished (hit 1,024).
  - Optimisation: pre-clip grad norm, clipped flag, entropy, LR.
  - Cost: generated tokens this step and cumulative, wall-clock seconds split into rollout and update, `torch.cuda.max_memory_allocated()`.
- The "format-only group" fraction is the single most diagnostic number for this ablation, because that is where the two arms assign very different advantages (see section 1). [INF]
- Evaluation: keep a cheap in-loop eval (the existing 128 problems, every 25-50 steps instead of every 10) for curves, and a separate final evaluation on a fixed held-out set of about 1,000 problems at the pre-declared final step. For each eval save per-problem correctness (problem id, correct 0/1, length, finished) so paired tests are possible later. [INF]
- Decode greedily for the final evaluation (deterministic, enables per-problem pairing), and optionally also sample at temperature 1 with a fixed eval generator; say which is primary. ThinkForge's `rollout` currently only samples. [INF from CODE]
- Raising `test_size` to about 1,000 removes about 870 rows from a training split that is far larger than 500 x 32 = 16,000 questions used; keep the same value in every arm. [INF from CODE; dataset size not checked]
- Stop writing all 256 texts each step; write a few samples every N steps to a JSONL file instead. Event files will otherwise grow by hundreds of MB per run. [INF]

### Gaps
- No cited paper reports "fraction of steps clipped" or pre-clip gradient norm as a diagnostic for this ablation; including them is my recommendation.
- Size of the Countdown-Tasks-3to4 dataset was not checked locally.

## 6. Statistics with only 3 seeds

### Takeaway
Three seeds per arm can show a large, consistent effect descriptively but cannot support a significance claim at seed level: the smallest possible two-sided exact p-value is 0.10 (unpaired) or 0.25 (paired). Report every run, the per-seed differences, and per-problem paired intervals for each checkpoint pair, and state the minimum detectable effect so a null is read as "inconclusive", not "no effect".

### Cited Findings
- rliable recommends interquartile mean, stratified bootstrap confidence intervals, performance profiles and probability of improvement, and says the median needs many runs. Input is a (runs x tasks) matrix. Install: `pip install -U rliable`. [FT] — [google-research/rliable](https://github.com/google-research/rliable); paper: [arXiv 2108.13264](https://arxiv.org/abs/2108.13264) (paper itself not re-read, MEM)
- Colas, Sigaud and Oudeyer give t-test and bootstrap guidelines for choosing the number of seeds, target power 0.8, and note that the deep RL papers reviewed by Henderson et al. used 5 seeds or fewer. Follow-up: "A Hitchhiker's Guide to Statistical Comparisons of RL Algorithms" (arXiv 1904.06979). [SNIP] — [arXiv 1806.08295](https://arxiv.org/abs/1806.08295v2), [arXiv 1904.06979](https://arxiv.org/pdf/1904.06979)
- Henderson et al. 2018: two groups of five seeds of the same algorithm and hyperparameters can give visibly and statistically different curves; implementation details and hyperparameters matter as much as the algorithm. [MEM] — [arXiv 1709.06560](https://arxiv.org/abs/1709.06560)
- "A Sober Look": seed-to-seed standard deviation of Pass@1 on small reasoning benchmarks is about 5-15 points; one AIME'24 question is worth 3.3 points; OpenRS's claimed gain is within noise (28.9 +/- 6.0 vs 28.7 +/- 4.8); recommends reporting mean and std and testing significance. That variance is evaluation-sampling variance on 30-40 question sets, not training-seed variance. [FT, partial] — [arXiv HTML](https://arxiv.org/html/2504.07086)
- 2610.04928 with two seeds: seed spread 0.002-0.018, largest arm gap 0.018, reported as within noise, no test; notes paired comparisons are more sensitive than the +/-1.1 point unpaired bar. [FT] — [arXiv HTML](https://arxiv.org/html/2610.04928v1)
- GDPO reports median and IQR over five runs. Dr. GRPO reports mean and std over three. [FT] — [GDPO](https://arxiv.org/html/2601.05242v1), [Dr. GRPO](https://arxiv.org/html/2503.20783v2)

Computed numbers (all [COMP])
- Exact permutation test floor: 3 vs 3 unpaired has 20 splits, minimum two-sided p = 0.10. Three paired differences have 8 sign patterns, minimum two-sided p = 0.25. For reference: 4 vs 4 gives 0.029, 5 vs 5 gives 0.008.
- Seed-level Welch/t-test, alpha 0.05 two-sided, power 0.8: minimum detectable difference is 3.07 between-seed standard deviations with 3 seeds per arm (5.65 with 2; 2.02 with 5; 1.32 with 10). Paired t with 3 pairs: 3.26 standard deviations of the differences. If the between-seed SD is 2 points, that is about 6 points; if 3 points, about 9. This assumes normality and a known-in-advance SD; with n = 3 the SD estimate itself is very rough.
- Binomial evaluation noise at accuracy 0.6: n = 128 gives SE 4.3 points (95% half-width 8.5); n = 1,000 gives SE 1.55 (half-width 3.0). Unpaired difference between two single checkpoints on 1,000 problems: half-width 4.3, minimum detectable effect about 6.1 points.
- Pooling 3 x 1,000 = 3,000 problem-evaluations per arm gives a binomial minimum detectable effect of about 3.5 points, but only for "these six checkpoints"; it ignores training-seed variance and overstates certainty about the method.
- McNemar on 1,000 shared problems for one checkpoint pair: minimum detectable difference is about 2.8, 4.0, 4.9, 5.6 points when 10%, 20%, 30%, 40% of problems are discordant.

### Inferences
- Two different questions, two different units:
  1. "Is checkpoint X better than checkpoint Y on this test set?" Unit is the problem; McNemar or a paired bootstrap over problems answers it.
  2. "Is the training procedure better?" Unit is the seed; n = 3. Per-problem tests do not answer this, because three checkpoints are three draws from the training distribution. [INF; in line with Agarwal et al. and Henderson et al., MEM]
- Honest minimum detectable effect for the method-level claim with 3 seeds x 1,000 problems: roughly 3 between-seed SDs, and never below about 3.5 points (the eval-noise floor). In practice plan for "we can see effects of about 6-10 points; smaller ones will look like nothing". [INF from COMP]
- What to report:
  - A table with every run: arm, seed, final greedy accuracy on the 1,000 set with a Wilson or bootstrap interval, format rate, mean length, unfinished rate.
  - Per-arm mean with min and max (with n = 3, min-max shows all the data; a standard deviation from 3 points is acceptable if n is stated, but no "+/-" without saying what it is).
  - The three paired differences (B - A per seed) listed individually, plus their mean.
  - For each seed, a McNemar exact p or paired-bootstrap interval for B - A on the shared problems, labelled as a checkpoint-level result.
  - Learning curves with all individual runs drawn as thin lines, mean as a thick line.
- rliable is of limited use here. With one task and 3 runs, the IQM is close to the median-weighted mean of three numbers, and a stratified bootstrap over 3 runs has only 10 distinct resamples; its intervals would look more precise than they are. Performance profiles need many runs or tasks. Cite the paper for the principle (show uncertainty, report all runs), and skip the library unless the study grows to 5+ seeds or multiple tasks. [INF/COMP]
- If the cheap GPU price holds, buying 5 seeds per arm instead of 3 is the highest-value upgrade: the exact-test floor drops from 0.10 to 0.008 and the detectable effect from about 3.1 to about 2.0 SDs. [COMP]
- Phrasing templates:
  - Null: "Across 3 seeds, final accuracy was X (min-max) with std normalisation and Y (min-max) without. The difference (Y - X = d; per-seed differences d1, d2, d3) is smaller than the spread between seeds. With 3 seeds per arm this design could only have detected differences larger than about M points, so we cannot distinguish a small effect in either direction from no effect."
  - Consistent direction: "Arm B was ahead in all 3 seeds (differences d1, d2, d3). With 3 seeds the smallest attainable two-sided exact p-value is 0.25 (paired), so we report this as a consistent direction, not a statistically significant result."
  - Avoid: "std normalisation does not matter", "B outperforms A", "significant" without a test whose unit is the seed.
- Snippet (stdlib only):

```python
from math import comb
def mcnemar_exact(a_correct, b_correct):
    """Two-sided exact McNemar on paired 0/1 lists for the same problems."""
    b = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    c = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return b, c, p

def paired_bootstrap(a, b, reps=10_000, seed=0):
    rng = np.random.default_rng(seed); a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), size=(reps, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return (b.mean() - a.mean()), np.percentile(d, [2.5, 97.5])
```

### Gaps
- The between-seed SD of final accuracy for GRPO-Zero on Countdown is unknown; nobody has published it. The pilot's three baseline runs will be the first estimate, and it will be imprecise.
- Colas et al.'s specific recommendations were not read in full text; Henderson et al. and Agarwal et al. are cited from memory.
- The discordant-pair rate between two Countdown checkpoints is unknown, so the McNemar sensitivity is a range.

## 7. Pre-registration-style practice and what TMLR / MLRC expect

### Takeaway
Write a one-page plan, commit it with a timestamp before the first paid run, and report deviations. TMLR's bar is that claims are supported by evidence and of interest to some readers; novelty is not required, but a re-run that surfaces no generalisable insight may be rejected, so the report should narrow claims to what 3 seeds support and state what was learned.

### Cited Findings
- TMLR criteria: (1) are the claims supported by accurate and convincing evidence, (2) would some of the audience be interested. Gaps can be fixed by adding experiments or by narrowing claims. Novelty of the method is not required; lack of state-of-the-art results is not grounds for rejection. [FT] — [TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html)
- TMLR on replications: a class report that re-runs a paper without generalisable insights may be rejected; a reproducibility study that systematically examines robustness and draws actionable lessons can qualify. The page does not mention negative results explicitly. [FT] — [TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html)
- 2610.04928 is a working example of the genre: single author, from-scratch trainer, about 100 GPU-hours on 48 GB cards stated, 2 seeds, says the variants are within seed noise, uses dot plots of per-seed values. [FT] — [arXiv HTML](https://arxiv.org/html/2610.04928v1)
- "A Sober Look" recommends releasing code, prompts and model outputs and documenting the full evaluation stack. [FT, partial] — [arXiv HTML](https://arxiv.org/html/2504.07086)

### Inferences
- Plan template (fill in and commit before running):
  1. Question and hypotheses. H1 (primary): final greedy accuracy on the held-out 1,000 differs between arm A and arm B at step N. H2 (secondary, mechanism): exact-format rate rises more slowly in arm B (predicted from the reward arithmetic in section 1 and from GDPO). H3: mean response length differs (Dr. GRPO).
  2. Primary metric, one number per run: greedy answer accuracy on the fixed test set at step N. Everything else is secondary or exploratory and labelled so.
  3. Arms, seeds (list the integers), steps N, eval schedule, all hyperparameters, hardware.
  4. Analysis: the table and plots in section 6, the exact tests, and the sentence templates for each outcome.
  5. Stopping and exclusion rules: no early stopping; crashed-for-infrastructure runs are rerun with the same seed and the rerun is disclosed; collapsed runs are kept.
  6. Budget and the fallback order (section 9).
- Report contents: compute statement (GPU model, price, hours per run, total hours including failed and pilot runs, total cost), full resolved config, code commit, seed list, software versions, every run's result, deviations from the plan, limitations (one model, one task, 3 seeds, short runs, single LR), and negative or null results stated plainly. [INF; the NeurIPS checklist and MLRC ask for these items, MEM]
- To clear TMLR's "generalisable insight" bar the report needs more than "we re-ran it": the mechanism diagnostics (format-only groups, clipping regime) are what make it more than a re-run. [INF from TMLR FT]

### Gaps
- ML Reproducibility Challenge guidelines were not fetched this session. From memory, recent MLRC editions route submissions through TMLR and ask for scope of reproducibility, methodology, what was easy and hard, and computational requirements; verify on the current MLRC site before relying on it. [MEM, unverified]
- No authoritative source on pre-registration for small ML studies was fetched; the template is my synthesis.

## 8. Experiment tracking with minimal dependencies

### Takeaway
Keep TensorBoard for live viewing but make an append-only JSONL file per run the source of truth, with the resolved config, seeds, arm, git commit and environment written at start; build the results table and plots from those files by script, never by hand.

### Cited Findings
- ThinkForge writes only TensorBoard scalars and text to `logs/<timestamp>`; nothing identifies arm or seed; the config is not copied. [CODE] — `train.py` lines 74-75, 163-182
- Checkpoints of the full `state_dict` are saved every 100 steps and at the last step. [CODE] — `train.py` lines 184-189; `config.yaml`
- The folder is not a git repository. [observed in this session's environment]

### Inferences
- `git init` and commit before the first run; refuse to start a paid run with a dirty tree, or at least record `git status --porcelain` output. Without a commit hash the runs cannot be tied to code. [INF]
- Run directory name: `runs/{arm}_seed{seed}_{YYYYmmdd-HHMMSS}/` containing `config_resolved.yaml`, `meta.json`, `train.jsonl`, `eval.jsonl`, `eval_final_per_problem.jsonl`, `samples.jsonl`, and the TensorBoard events.
- JSONL over TensorBoard as source of truth: plain text, survives crashes line by line, diff-able, readable with the standard library; TensorBoard event files need the tensorboard package to parse and are awkward to merge. Flush after every line. [INF]
- A 3B-parameter checkpoint is on the order of 6 GB in bf16 or 12 GB in fp32; six runs x five checkpoints would need tens to low hundreds of GB of paid disk. Save only the final checkpoint (plus at most one midpoint), or evaluate in-run and delete. The stored dtype was not checked. [INF, rough]
- Snippets:

```python
def write_meta(run_dir, cfg):
    def sh(*a):
        try: return subprocess.check_output(a, text=True).strip()
        except Exception: return None
    meta = {"git_commit": sh("git", "rev-parse", "HEAD"),
            "git_dirty": bool(sh("git", "status", "--porcelain")),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "python": sys.version,
            "argv": sys.argv, "start_utc": datetime.utcnow().isoformat()}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (run_dir / "config_resolved.yaml").write_text(yaml.safe_dump(cfg))

def log_jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n"); f.flush()
```

```python
# make_table.py: one row per run, built only from files
rows = []
for d in sorted(Path("runs").iterdir()):
    cfg = yaml.safe_load((d / "config_resolved.yaml").read_text())
    per = [json.loads(l) for l in open(d / "eval_final_per_problem.jsonl")]
    acc = sum(p["correct"] for p in per) / len(per)
    rows.append((cfg["training"]["adv_mode"], cfg["training"]["random_seed"], len(per), acc))
print("| arm | seed | n | acc |\n|---|---|---|---|")
for r in rows: print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.3f} |")
```

- Keep failed and pilot runs in the directory with a `status` field; the compute statement should count them. [INF]

### Gaps
- No external source was consulted for this section; it is engineering judgement grounded in the code.

## 9. Budget plan

### Takeaway
At $0.33/h the budget is not the constraint: even 3 arms x 5 seeds x 300 steps (about $29-35) fits in $50, so spend on seeds first. At $1.86/h, $50 buys only about 1,000-1,200 steps in total, which is 2 arms x 3 seeds x 150-200 steps and is too short to say much; $100 buys 2 arms x 3 seeds x 300 steps with little slack. All of this depends on an unmeasured step time, so a 20-step timing pilot comes first.

### Cited Findings
- Step-time basis: about 70 s/step (4 days / 4,900 steps, GPU not stated) and about 86 s/step (12 days / about 12,000 steps, one RTX 4090), both derived from totals that include evaluation and checkpointing at upstream defaults. [FT, derived] — [GRPO-Zero issue #7](https://github.com/policy-gradient/GRPO-Zero/issues/7)
- Mini-R1: 45-60 s/step on 4 x H100 with vLLM (different stack). [FT] — [philschmid.de](https://www.philschmid.de/mini-deepseek-r1)
- 2610.04928 spent about 100 GPU-hours in total on RTX A6000 48 GB cards for a 1B model. [FT] — [arXiv HTML](https://arxiv.org/html/2610.04928v1)

Computed (all [COMP]; "after reserve" keeps 15% for setup, downloads, pilot, final evaluations and crashes)

| Budget | Price | GPU-hours | Steps at 70 s (raw / after reserve) | Steps at 86 s (raw / after reserve) |
|---|---|---|---|---|
| $50 | $0.33/h | 151.5 | 7,792 / 6,623 | 6,342 / 5,391 |
| $100 | $0.33/h | 303.0 | 15,584 / 13,246 | 12,684 / 10,782 |
| $50 | $1.86/h | 26.9 | 1,382 / 1,175 | 1,125 / 956 |
| $100 | $1.86/h | 53.8 | 2,764 / 2,350 | 2,250 / 1,912 |

| Design (arms x seeds x steps) | Total steps | Hours (70-86 s) | Cost at $0.33/h | Cost at $1.86/h |
|---|---|---|---|---|
| 2 x 2 x 200 | 800 | 15.6-19.1 | $5-6 | $29-36 |
| 2 x 3 x 150 | 900 | 17.5-21.5 | $6-7 | $33-40 |
| 2 x 3 x 200 | 1,200 | 23.3-28.7 | $8-9 | $43-53 |
| 2 x 3 x 300 | 1,800 | 35.0-43.0 | $12-14 | $65-80 |
| 3 x 3 x 300 | 2,700 | 52.5-64.5 | $17-21 | $98-120 |
| 2 x 3 x 500 or 2 x 5 x 300 | 3,000 | 58.3-71.7 | $19-24 | $109-133 |
| 3 x 3 x 500 or 3 x 5 x 300 | 4,500 | 87.5-107.5 | $29-35 | $163-200 |

One run takes 5.8-7.2 h at 300 steps and 9.7-11.9 h at 500 steps. [COMP]

### Inferences
- Evaluation cost: an eval batch is 128 sequences for up to 2,048 tokens versus a training rollout of 256 sequences for up to 1,024, so one 128-problem eval should cost at most about one training step. A 1,000-problem final evaluation is then roughly 8 such batches, on the order of 10 minutes per checkpoint; six runs is about an hour. This is an estimate from the code structure, not a measurement. [INF from CODE]
- The $0.33/h and $1.86/h cards are different hardware. An older 48 GB card may be slower than a 4090, so 86 s/step may be optimistic at the low price. Time 20 steps and one eval, then recompute the tables before committing. [INF]
- Recommended minimal design: **2 arms (A std, B center) x 3 seeds x 300 steps**, in-loop eval on 128 problems every 25-50 steps, final greedy eval on 1,000 problems at step 300, final checkpoint only. About $12-14 at $0.33/h; about $65-80 at $1.86/h.
- If on the cheap card, upgrade in this order: (1) 5 seeds per arm; (2) arm C `center_batch` with the same seeds; (3) 500 steps. All three together (3 x 5 x 300) are about $29-35.
- Fallback order if money runs short: (1) drop arm C; (2) drop in-loop eval frequency; (3) cut steps to 200 for all runs not yet started, and report everything at step 200 including the longer runs; (4) go to 2 seeds and call it a pilot. Never shorten one arm only.
- Run order: pilot (20 steps, timing and the step-1 identity check), then seed 1 arm A, seed 1 arm B, seed 2 arm A, seed 2 arm B, and so on. If the budget ends early, complete pairs remain. [INF]
- Count idle time: a rented GPU bills while models download and while the student sleeps after a run ends. Chain runs in one shell script that shuts the instance down at the end. Storage for checkpoints may be billed separately. [INF]

### Gaps
- No measured step time for ThinkForge on any 48 GB GPU; the whole plan scales linearly with it.
- Actual evaluation time, checkpoint size and storage price are unmeasured.
- Current December 2026 rental prices were not checked; the $0.33-1.86/h range is taken from the brief.

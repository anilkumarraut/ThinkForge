# Hand-written LoRA in plain PyTorch for ThinkForge (Qwen2-style transformer, GRPO fine-tuning), as of December 2026

Reader notes on how claims are labelled:

- **[paper]** full paper text read (HTML version). **[abstract]** only the arXiv abstract page was read.
- **[blog]** / **[doc]** / **[source]** blog post, official documentation page, or library source file read.
- **[repo]** read directly in the ThinkForge files on disk (line numbers given).
- **[computed]** arithmetic done by me from stated dimensions; formula given so it can be rechecked.
- **[inference]** my reasoning from the above; not stated by any source.
- **[secondary]** a third-party copy or a search-result snippet, not the primary page.
- **[recalled, unverified]** from memory, not re-read in this session.
- All web pages were read through a fetch tool that summarises pages, so "quotes" are short excerpts relayed by that tool. Treat exact wording as close but re-check before quoting in a report.
- **No code in this file was executed.** PyTorch is not installed in the local Python on this laptop (`import torch` fails), so every snippet is unrun reference code. The student should treat the tests in the verification section as the real check.
- PyTorch docs were read at the pinned 2.6 URLs. The "stable" docs URL now redirects to 2.15.

---

## 1. LoRA formulation (arXiv 2106.09685) and what rsLoRA, DoRA and LoRA+ change

### Takeaway
Use plain LoRA: `h = W0 x + (alpha/r) * B(A x)`, A random, B zero, base frozen, dropout 0. rsLoRA, DoRA and LoRA+ are not needed for phase 1; rsLoRA is only a re-scaling of alpha at a fixed rank, DoRA adds training cost, and LoRA+ is an optional two-learning-rate ablation.

### Cited Findings
- Forward pass: "For h = W0x, our modified forward pass yields: h = W0x + ΔWx = W0x + BAx" (§4.1). **[paper]** — [LoRA, ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2106.09685)
- Initialisation: "We use a random Gaussian initialization for A and zero for B, so ΔW = BA is zero at the beginning of training." **[paper]** — [LoRA](https://ar5iv.labs.arxiv.org/html/2106.09685)
- Scaling: "We then scale ΔWx by α/r, where α is a constant in r."; "tuning α is roughly the same as tuning the learning rate"; "we simply set α to the first r we try and do not tune it". **[paper]** — [LoRA](https://ar5iv.labs.arxiv.org/html/2106.09685)
- Merging: "we can explicitly compute and store W = W0 + BA and perform inference as usual" (no added inference latency). **[paper]** — [LoRA](https://ar5iv.labs.arxiv.org/html/2106.09685)
- The original paper adapted attention weights only: "We limit our study to only adapting the attention weights for downstream tasks and freeze the MLP modules". **[paper]** — [LoRA](https://ar5iv.labs.arxiv.org/html/2106.09685)
- Reported savings on GPT-3 175B: VRAM "from 1.2TB to 350GB", checkpoint "from 350GB to 35MB" (r = 4, query and value only), and "a 25% speedup during training". **[paper]** — [LoRA](https://ar5iv.labs.arxiv.org/html/2106.09685)
- Microsoft loralib `Linear`: `scaling = lora_alpha / r`; `lora_A` gets `kaiming_uniform_(a=sqrt(5))`, `lora_B` zeros; forward adds `dropout(x)` passed through A then B times scaling; `train(False)` merges into `weight`, `train(True)` un-merges. The in-code comment about init contradicts the code (the code is A random, B zero). **[source]** — [loralib/layers.py](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py)
- PEFT uses the same defaults: `nn.init.kaiming_uniform_(lora_A.weight, a=math.sqrt(5))`, `nn.init.zeros_(lora_B.weight)`; the Gaussian option is `normal_(std=1/r)`; forward is `result = result + lora_B(lora_A(dropout(x))) * scaling`. **[source]** — [peft/tuners/lora/layer.py](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py)
- rsLoRA: scaling becomes `lora_alpha / math.sqrt(r)` instead of `lora_alpha / r` (PEFT source). The paper's abstract says dividing by the rank causes "slowed learning and stunted performance for LoRA with higher-rank adapters". **[source] + [abstract]** — [PEFT layer.py](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py); [rsLoRA, arXiv 2312.03732](https://arxiv.org/abs/2312.03732)
- DoRA: splits each pretrained weight into magnitude and direction, applies LoRA to the direction, and claims no extra inference overhead after merging; reports consistent gains over LoRA on LLaMA, LLaVA and VL-BART. **[abstract]** — [DoRA, arXiv 2402.09353](https://arxiv.org/abs/2402.09353)
- LoRA+: gives A and B different learning rates with a "well-chosen ratio"; abstract claims about 1–2% better results and up to about 2x faster fine-tuning at the same compute. The abstract does not state the ratio. **[abstract]** — [LoRA+, arXiv 2402.12354](https://arxiv.org/abs/2402.12354)
- "LoRA Without Regret" used alpha = 32 with alpha/r scaling, A uniform with scale 1/sqrt(d_in), B zero, the same learning rate for A and B, and says the authors "were unable to improve on these hyperparameters". It also states that 1/r scaling makes the optimal learning rate roughly rank-independent (it changes by less than 2x between rank 4 and rank 512). **[blog]** — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)

### Inferences
- `kaiming_uniform_(a=sqrt(5))` on a `(r, in)` matrix gives U(−1/sqrt(in), +1/sqrt(in)): gain = sqrt(2/(1+5)) = sqrt(1/3), bound = gain·sqrt(3/fan_in) = 1/sqrt(fan_in). So the loralib/PEFT default is the same init the Thinking Machines post describes. **[computed]**
- At a fixed rank rsLoRA is only a relabelling: alpha/sqrt(r) equals alpha'/r with alpha' = alpha·sqrt(r). It matters only when sweeping rank with alpha held constant. The Thinking Machines result (alpha/r keeps the best LR nearly constant across ranks) and the rsLoRA claim (alpha/r stunts high ranks) point in different directions; the sources conflict and I did not resolve it. For ranks 1–32 here it is not worth adding. **[inference]**
- DoRA needs the column norm of the full `W0 + sBA` on every training forward, so it materialises a full-size matrix per adapted layer per step (and again during checkpoint recomputation). That removes much of LoRA's time and memory advantage in training. Not worth it for phase 1. **[inference; DoRA training cost not read from the paper]**
- LoRA+ is cheap to try (two optimizer param groups, B with a larger LR) but adds a hyperparameter to an already noisy RL comparison. Leave it as an optional ablation. The commonly cited ratio of about 16 is **[recalled, unverified]**.
- Dropout must be 0.0 in this codebase. `train.py` line 93 calls `.train()` once and neither `train.py` nor `thinkForge.py` ever calls `.eval()`, so any LoRA dropout would also be active during rollouts and evaluation, making the sampling policy differ from the trained policy. **[repo + inference]**
- Do not copy loralib's "merge on `.eval()`, un-merge on `.train()`" behaviour. With bfloat16 base weights the un-merge is not exact (see section 6). **[inference]**

### Gaps
- rsLoRA, DoRA and LoRA+ were read at abstract level only; no numbers from their experiments are verified here.
- QLoRA was not read in this session. It is not applicable anyway (plain PyTorch, no 4-bit quantisation library).
- No source tests rsLoRA, DoRA or LoRA+ specifically under GRPO.

---

## 2. Which modules, rank, alpha and learning rate for RL/GRPO on 1.5B–3B models

### Takeaway
Adapt all seven linear layers in every block (q, k, v, o, gate, up, down), start with rank 8–32 (rank 1 is a legitimate extra arm), alpha 32 with alpha/r scaling, dropout 0, and a LoRA learning rate about 10x the full fine-tuning rate, confirmed by a small sweep. Published settings disagree by about 100x on learning rate and two small-budget papers report LoRA+GRPO failing, so a sweep is necessary.

### Cited Findings

**LoRA Without Regret (Thinking Machines, 2025)** **[blog]** — [thinkingmachines.ai/blog/lora](https://thinkingmachines.ai/blog/lora/)
- Layers: "applying LoRA to the attention matrices shows no additional benefits beyond applying it to the MLPs only". Attention-only rank 256 (0.25B params) underperformed MLP-only rank 128 (0.24B params).
- Ranks 1–512 tested; alpha = 32; scaling alpha/r; constant LR, no warmup.
- Learning rate: "the optimal LR for LoRA is consistently 10x the one used for FullFT" (fitted multiplier 9.8); about 15x for short runs (roughly under 100 steps), described as anecdotal.
- RL: Llama-3.1-8B on GSM8K and MATH, Qwen3-8b-Base on DeepMath; policy gradient with importance sampling and GRPO-like group mean centring. "LoRA fully matches the learning performance of FullFT", "even with ranks as low as 1".
- Capacity argument: policy gradient gives O(1) bits per episode; MATH example about 10,000 problems × 32 samples ≈ 320,000 bits against about 3M parameters for rank-1 on Llama-3.1-8B.
- Batch size: LoRA's gap to full fine-tuning grows with batch size in an SFT experiment and does not depend on rank.
- Compute: LoRA uses "slightly more than ⅔" of full fine-tuning FLOPs per pass.
- Weight decay is not mentioned.

**Hugging Face TRL reproduction** **[doc, full page text read]** — [TRL: LoRA Without Regret](https://huggingface.co/docs/trl/main/en/lora_without_regret)
- Comparison table (SmolLM3-3B, OpenR1-Math-220k, 500 steps): LoRA `learning_rate 1.0e-5`, `lora_r 1`, `lora_alpha 32`, `lora_dropout 0.0`, `lora_target_modules all-linear`, `max_completion_length 4096`; full fine-tuning `learning_rate 1.0e-6`. The page says the LoRA reward curve matches full fine-tuning and uses much less memory (figures only, no numbers in text).
- Python GRPO example: `LoraConfig(r=1, lora_alpha=32, target_modules="all-linear")`, `learning_rate=5e-5`, `num_generations=8`, model Qwen/Qwen3-0.6B.
- CLI GRPO example: `--learning_rate 1.0e-6 --lr_scheduler_type cosine --max_grad_norm 1.0 --beta 0.0 --num_generations 16 --gradient_accumulation_steps 8 --lora_r 1 --lora_alpha 32 --lora_dropout 0.0 --max_steps 200`.
- Rank guidance table: RL, any dataset size, rank 1–32; SFT at post-training scale, rank 256. Recommends an effective batch size under 32.
- The page is internally inconsistent on learning rate (5e-5 in the Python example, 1e-6 in the CLI example, 1e-5 in the results table) and its model table links are mislabelled. Trust the results table most; it is the one tied to a reported run.

**Tina (arXiv 2504.15777)** **[paper]** — [Tina HTML](https://arxiv.org/html/2504.15777v1)
- Base DeepSeek-R1-Distill-Qwen-1.5B; LoRA rank 32, alpha 128, dropout 0.05; target modules "query, key, value, dense"; LR 1e-6; AdamW betas (0.9, 0.999); cosine schedule, warmup ratio 0.1; total batch 32; 4 generations per prompt; max completion 3584; BF16-mixed; 2× L40S; 1 epoch.
- Rank ablation (Tina-LIMR average): r4 47.72, r8 47.89, r16 48.92 (best), r32 48.47, r64 46.95.
- LR ablation: 5e-6 47.87, 1e-6 48.47 (best), 5e-7 47.91.
- Best model: 43.33% Pass@1 on AIME24 at about $9. **[abstract]** — [arXiv 2504.15777](https://arxiv.org/abs/2504.15777)

**Unsloth GRPO defaults** **[secondary: Hugging Face LLM course copy of the Unsloth notebook]** — [HF LLM course ch. 12.6](https://huggingface.co/learn/llm-course/en/chapter12/6)
- `lora_rank = 32`, `lora_alpha = lora_rank`, `target_modules = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]` with the comment "Remove QKVO if out of memory"; `load_in_4bit = True`; `max_seq_length = 1024`.
- `learning_rate = 5e-6`, betas (0.9, 0.99), `weight_decay = 0.1`, `warmup_ratio = 0.1`, cosine schedule, `optim = "paged_adamw_8bit"`, `num_generations = 6`, `max_steps = 250`, `max_grad_norm = 0.1`.
- Unsloth's own tutorial page gives no values in text (they are in screenshots) but says "We would recommend you train for at least 300 steps". **[doc]** — [Unsloth GRPO tutorial](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/tutorial-train-your-own-reasoning-model-with-grpo)

**Reported LoRA + GRPO failures**
- arXiv 2601.06677, "Plasticity vs. Rigidity: The Impact of Low-Rank Adapters on Reasoning on a Micro-Budget" (Khan, Tafveez, Bhatti): GRPO in verl, single A40 48GB, about 300 update steps, 8 generations per prompt, max response 3584 tokens; ranks 8, 64, 256; models Qwen2.5-1.5B-Instruct, Llama-3.2-1B-Instruct, Qwen2.5-Math-1.5B, Qwen3-0.6B, DeepScaleR-1.5B-Preview. Abstract: rank-8 adapters "consistently fail", rank 256 gives gains. Alpha, learning rate, target modules and dropout are not reported (limitations section says fixed values were used). Proposed reason: low rank anchors the policy to initialisation. **[paper]** — [arXiv 2601.06677](https://arxiv.org/html/2601.06677)
- Same paper, results table: only DeepScaleR-1.5B-Preview clearly improves (AIME24 Pass@1 28.9 → 40.0); Qwen2.5-Instruct-1.5B is unchanged (2.5 → 2.5), Llama-3.2-1B unchanged (1.0 → 1.0). This sits awkwardly with the abstract's wording about "standard instruction-tuned models"; I could not reconcile the two from the fetched text. **[paper, unresolved]** — [arXiv 2601.06677](https://arxiv.org/html/2601.06677)
- arXiv 2504.20834, "Token-Efficient RL for LLM Reasoning" (Lee, Tong): Qwen2-1.5B, LoRA on query and value projections only, in the last 1/3 of layers (SVAMP, rank 16) or last 1/4 (multiplication, rank 8); LR 1e-4, AdamW, float32, effective batch 1, group size 8, max 300 tokens, A100 40GB. Results: SVAMP base 45.0%, GRPO 46.7%, S-GRPO 70.3%, T-SPMO 71.6%; multiplication base 3.9%, GRPO 4.4%, S-GRPO 22.9%, T-SPMO 70.0%. "Surprisingly, full-token GRPO under LoRA fails to improve over the base model". No full fine-tuning comparison; the authors say GRPO "may overfit under LoRA fine-tuning or require more extensive hyperparameter exploration". Alpha not reported. **[paper]** — [arXiv 2504.20834](https://arxiv.org/html/2504.20834)

**ThinkForge baseline** **[repo]** — `C:\Users\anilk\Downloads\ThinkForge\config.yaml`
- Full fine-tuning at LR 1e-5, weight decay 0, betas (0.9, 0.999), grad clip 1.0, 256 episodes per step (32 questions × 8 answers), micro-batch 2, max_gen_len 1024, 500 steps, eval every 10 steps on 128 test items.

### Inferences
- Suggested starting configuration: all seven linears in all 36 blocks, r = 16, alpha = 32, dropout 0, weight decay 0, LR sweep {1e-5, 3e-5, 1e-4}, then add r = 1 and r = 32 arms at the best LR. 1e-4 is the 10x rule applied to the repo's 1e-5; the lower values hedge against the TRL and Tina numbers. **[inference]**
- The step size on ΔW scales roughly with LR × (alpha/r). Published settings span a wide range: TRL r=1, alpha=32 (scale 32) at 1e-5; Tina r=32, alpha=128 (scale 4) at 1e-6; Unsloth r=32, alpha=32 (scale 1) at 5e-6; 2504.20834 at 1e-4. So a learning rate cannot be copied without also copying alpha/r. **[computed scales; inference]**
- The two failure papers do not contradict "LoRA Without Regret" directly. 2504.20834 adapted only q and v in the last third or quarter of layers, which is the attention-only setup the blog found weakest, and had no full fine-tuning baseline. 2601.06677 did not report alpha or LR and ran about 300 steps. Both are short-budget, single-configuration results. **[inference]**
- Capacity is not the constraint here: 500 steps × 256 episodes = 128,000 episodes, about 128k bits at roughly 1 bit per episode, against 1.87M parameters at rank 1. **[computed from the blog's argument]**
- Risk to flag: ThinkForge updates on 256 episodes per optimizer step, well above the "effective batch under 32" advice. The batch-size finding was measured in supervised fine-tuning, so whether it transfers to this GRPO setup is unknown. **[inference]**
- The repo's clip threshold of 1.0 was chosen for full fine-tuning gradient norms. Adapter gradient norms are on a different scale, so log the pre-clip norm in the LoRA arm and check whether clipping fires on every step. **[inference]**

### Gaps
- Unsloth's current notebook was not read directly; values come from a Hugging Face course copy and may be dated.
- No source reports LoRA versus full fine-tuning for Qwen2.5-3B on the Countdown task.
- The Thinking Machines post was read through a summary; the RL learning rates it used are not in my notes.
- 2601.06677's per-rank numeric results are only in figures.

---

## 3. Parameter and memory arithmetic for Qwen2.5-3B

### Takeaway
All-linear LoRA adds `1,870,848 × r` trainable parameters (0.06% of the model at r = 1, 1.94% at r = 32). It removes about 18.5 GB (17.2 GiB) of gradient and AdamW state from the GPU compared with stock full fine-tuning, and shrinks checkpoints from about 6.2 GB to 7.5–240 MB. It does not reduce activation memory.

### Cited Findings
- Dimensions: hidden 2048, intermediate 11008, 16 heads, 2 KV heads, 36 layers, vocab 151936, tied embeddings; head_dim = 2048/16 = 128, so k_proj and v_proj output 2 × 128 = 256. **[repo]** — `C:\Users\anilk\Downloads\ThinkForge\qwen2_model.py` lines 11–33, 79–100
- A LoRA pair on a Linear(in, out) adds `r × (in + out)` parameters (A is r×in, B is out×r). **[source]** — [loralib/layers.py](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py)
- `train.py` line 188 saves the whole `model.state_dict()` at each checkpoint. **[repo]** — `C:\Users\anilk\Downloads\ThinkForge\train.py`
- `MemoryEfficientAdamW`, when enabled, keeps both moment buffers on CPU in float32 and skips parameters whose `.grad` is None (line 58); when disabled it is stock `torch.optim.AdamW`. `config.yaml` sets `memory_efficient_adamw: false`. **[repo]** — `C:\Users\anilk\Downloads\ThinkForge\optimizer.py`
- LoRA's original claim was roughly 3x lower GPU memory. **[abstract]** — [arXiv 2106.09685](https://arxiv.org/abs/2106.09685)

### Inferences (all **[computed]**)

Per-layer LoRA parameters = r × Σ(in + out):

| Module | in → out | in + out |
| --- | --- | --- |
| q_proj | 2048 → 2048 | 4,096 |
| k_proj | 2048 → 256 | 2,304 |
| v_proj | 2048 → 256 | 2,304 |
| o_proj | 2048 → 2048 | 4,096 |
| gate_proj | 2048 → 11008 | 13,056 |
| up_proj | 2048 → 11008 | 13,056 |
| down_proj | 11008 → 2048 | 13,056 |
| Sum per block | | 51,968 |

Formula: `trainable = 36 × 51,968 × r = 1,870,848 × r`. Attention-only would be 36 × 12,800 × r = 460,800 × r; MLP-only 36 × 39,168 × r = 1,410,048 × r.

Base model size: embedding 151,936 × 2048 = 311,164,928; per block 77,076,992 (attention 9,439,744 including q/k/v biases, MLP 67,633,152, two norms 4,096); 36 blocks = 2,774,771,712; final norm 2,048. Total 3,085,938,688 (output head is tied, so not counted twice).

| Rank | Trainable params | Share of 3.086B | Adapter file, float32 | GPU for adapter param + grad + 2 Adam buffers (16 B/param) |
| --- | --- | --- | --- | --- |
| 1 | 1,870,848 | 0.061% | 7.48 MB | 29.9 MB |
| 8 | 14,966,784 | 0.485% | 59.87 MB | 239.5 MB |
| 16 | 29,933,568 | 0.970% | 119.73 MB | 478.9 MB |
| 32 | 59,867,136 | 1.940% | 239.47 MB | 957.9 MB |

GPU memory, full fine-tuning with stock AdamW in bfloat16 (2 bytes per value):
- Weights: 3,085,938,688 × 2 B = 6.17 GB (5.75 GiB).
- Gradients: 6.17 GB.
- AdamW exp_avg + exp_avg_sq: 12.34 GB. This assumes the buffers take the parameter's dtype, which is how stock AdamW allocates state. **[recalled, unverified]**
- Fixed total 24.7 GB (23.0 GiB) before any activations.

With LoRA: weights 6.17 GB plus the small adapter column above. Saving ≈ 18.5 GB (17.2 GiB) minus 0.03–0.96 GB. If the full fine-tuning arm instead runs with `memory_efficient_adamw: true`, its Adam state lives on the CPU (24.7 GB of host RAM in float32), so the GPU saving from LoRA drops to the 6.17 GB of gradients, while the full arm pays in step time for CPU–GPU transfers.

- Activation memory is essentially unchanged. Gradients still have to flow back through every block to reach the adapters in block 0, and checkpointing stores the same block-boundary activations. Peak memory during rollout (KV cache for 256 sequences) is also unchanged. So the measured peak-memory ratio will be smaller than the fixed-cost ratio above. **[inference]**
- Full checkpoint: about 6.17 GB per save in bfloat16, five saves in a 500-step run at the configured interval of 100. Adapter-only saves are 26–825 times smaller for r = 32 down to r = 1. **[computed]**

### Gaps
- No measured peak-memory numbers for this codebase; the figures above are fixed costs only.
- AdamW state dtype following the parameter dtype was not re-read in the PyTorch source.

---

## 4. Precision: float32 adapters on a bfloat16 base under autocast

### Takeaway
Keep A and B as float32 parameters and leave the base in bfloat16. Under `torch.autocast(dtype=bfloat16)` the adapter's linear ops run in bfloat16 on cast copies of the weights, while the stored weights, gradients and AdamW state stay float32. That is the standard "float32 master weights" arrangement and it avoids the bfloat16 problem of small updates rounding to nothing.

### Cited Findings
- Autocast guidance: "You should not call half() or bfloat16() on your model(s) or inputs when using autocasting." **[doc]** — [PyTorch 2.6 AMP](https://docs.pytorch.org/docs/2.6/amp.html)
- `linear`, `matmul`, `mm`, `bmm`, `addmm` are in the list of CUDA ops that autocast to the lower precision; the CPU bfloat16 list also contains `linear`, `mm`, `bmm`, `addmm` and `scaled_dot_product_attention`. **[doc]** — [PyTorch 2.6 AMP](https://docs.pytorch.org/docs/2.6/amp.html)
- "Backward ops run in the same type that autocast used for corresponding forward ops." and "Backward passes under autocast are not recommended." **[doc]** — [PyTorch 2.6 AMP](https://docs.pytorch.org/docs/2.6/amp.html)
- In-place ops and ops with `out=` are allowed inside autocast regions but "won't go through autocasting". **[doc]** — [PyTorch 2.6 AMP](https://docs.pytorch.org/docs/2.6/amp.html)
- ThinkForge wraps both forward passes in autocast: rollout at `thinkForge.py` line 61, policy update at line 192; `loss.backward()` at line 213 is outside the autocast block, as the docs recommend. **[repo]** — `C:\Users\anilk\Downloads\ThinkForge\thinkForge.py`
- The stale-weight problem: with everything in bfloat16, "updates are too small to modify bfloat16 weight"; listed fixes are "keep weights in float32 (precise) and bfloat16 (approximate)" or keep a bfloat16 correction term, both described as competitive with float32 training. **[source: README]** — [arogozhnikov/adamw_bfloat16](https://github.com/arogozhnikov/adamw_bfloat16/blob/main/README.md)
- arXiv 2610.37719 (Oct 2026): training bf16 parameters without an fp32 master copy "freezes 36-99% of coordinates" and can lower its leverage metric "up to sevenfold". **[abstract]** — [arXiv 2610.37719](https://arxiv.org/abs/2610.37719)
- NVIDIA's mixed-precision guide says bf16's short mantissa means small updates can be rounded away, that stock AdamW on bf16 parameters also keeps its state in bf16, and recommends fp32 master weights with bf16 compute. **[secondary: search snippet, page not opened]** — [NVIDIA NeMo AutoModel mixed precision](https://docs.nvidia.com/nemo/automodel/nightly/guides/mixed-precision-training.html)
- PEFT handles mismatched dtypes by casting the input to the adapter's dtype before the adapter path (`x = self._cast_input_dtype(x, lora_A.weight.dtype)`). **[source]** — [PEFT layer.py](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py)

### Inferences
- What autocast does with a float32 `F.linear(x_bf16, A_fp32)`: because `linear` is on the autocast list, both inputs are cast to bfloat16 for the op and the result is bfloat16. The parameter itself is untouched, and the gradient arrives back at it in float32 through the cast. So output dtype matches the base layer's output and no manual casting is needed inside autocast. **[inference from the doc; not executed]**
- Outside autocast, a bfloat16 activation with a float32 adapter weight raises a dtype mismatch. In ThinkForge both call sites are under autocast, so this only bites in ad-hoc scripts and tests. Either run tests in all-float32, wrap them in `torch.autocast("cpu", dtype=torch.bfloat16)`, or cast as PEFT does. Casting activations to float32 unconditionally would cost memory on the 11008-wide MLP path, so prefer relying on autocast. **[inference]**
- Size of the rounding problem, worked out: bfloat16 has 8 significant bits, so for a weight in [2^e, 2^(e+1)) the spacing is 2^(e−7) and an update smaller than 2^(e−8) is rounded away. An Adam step is about the learning rate in size. At LR 1e-5 that means every weight with |w| ≥ 2^−8 ≈ 0.0039 does not move on a single step. At LR 1e-4 the threshold is |w| ≥ 2^−5 ≈ 0.031. **[computed]**
- That directly affects the existing full fine-tuning baseline (bfloat16 parameters, AdamW, LR 1e-5), not only LoRA. It is consistent with the 36–99% frozen-coordinate figure above, though I have not measured Qwen2.5-3B's weight magnitudes. This is a confound for the comparison in section 9. **[inference]**
- Float32 adapters avoid it: float32 spacing near 0.01 is about 1e-9, far below a 1e-5 step, and B starts at exactly zero where any update registers. The adapter's AdamW buffers are float32 too, so the 0.999 moving average is not corrupted. **[computed + inference]**
- The compute still happens in bfloat16, so the adapter's contribution `s·B(Ax)` is rounded when added to the base output. That is ordinary mixed-precision noise and is not cumulative, unlike rounding in the stored weights. **[inference]**
- Practical traps specific to this repo: `train.py` line 68 sets the default device to CUDA, so new parameters land on the GPU, but create A and B with explicit `device=base.weight.device, dtype=torch.float32` anyway. Never call `model.to(torch.bfloat16)` or `model.bfloat16()` after injection; it would silently convert the adapters. **[repo + inference]**

### Gaps
- Autocast's handling of mixed float32/bfloat16 inputs to `linear` is inferred from the op lists; the docs page (as relayed) does not spell out that exact case, and I could not run it locally.
- The adamw_bfloat16 README gives no numeric example; the thresholds above are my own arithmetic.
- arXiv 2610.37719 was read at abstract level only and is a single-author preprint.

---

## 5. Gradient checkpointing with all base parameters frozen

### Takeaway
The repo already uses `use_reentrant=False`, which is the variant that does not need any input to require grad. Frozen embeddings and frozen base weights are fine; do not set `requires_grad` on the embedding output. Confirm with the CPU gradient test in section 8.

### Cited Findings
- "At least one input and output must have requires_grad=True for the reentrant variant. If this condition is unmet, the checkpointed part of the model will not have gradients. The non-reentrant version does not have this requirement." **[doc]** — [PyTorch 2.6 checkpoint](https://docs.pytorch.org/docs/2.6/checkpoint.html)
- "It is recommended that you use use_reentrant=False." and "The use_reentrant parameter should be passed explicitly." **[doc]** — [PyTorch 2.6 checkpoint](https://docs.pytorch.org/docs/2.6/checkpoint.html)
- "The reentrant variant does not record the autograd graph during the forward pass, as it runs with the forward pass under torch.no_grad(). The non-reentrant version does record the autograd graph". **[doc]** — [PyTorch 2.6 checkpoint](https://docs.pytorch.org/docs/2.6/checkpoint.html)
- Warning: "If the function invocation during the backward pass differs from the forward pass, e.g., due to a global variable, the checkpointed version may not be equivalent, potentially causing an error being raised or leading to silently incorrect gradients." **[doc]** — [PyTorch 2.6 checkpoint](https://docs.pytorch.org/docs/2.6/checkpoint.html)
- Signature: `torch.utils.checkpoint.checkpoint_sequential(functions, segments, input, use_reentrant=None, **kwargs)`. **[doc]** — [PyTorch 2.6 checkpoint](https://docs.pytorch.org/docs/2.6/checkpoint.html)
- ThinkForge's training forward builds one function per block plus the final norm and the tied output projection, and calls `checkpoint_sequential(pipe, len(pipe), h, use_reentrant=False)`, so every block is its own segment. The input `h` is `self.embed_tokens(tokens)`. **[repo]** — `C:\Users\anilk\Downloads\ThinkForge\qwen2_model.py` lines 252–265

### Inferences
- With the embedding frozen, `h` has `requires_grad=False`. Under the old reentrant variant that would silently give block 0's adapters no gradient (the well-known "None of the inputs have requires_grad=True" warning), which is why PEFT-style code forces the embedding output to require grad. That workaround is unnecessary here and should not be added. **[inference from the doc]**
- The pipeline's last function is `output_proj`, which multiplies by `embed_tokens.weight.T`. With the embedding frozen this segment has no trainable parameters; gradients simply pass through it to the blocks. **[repo + inference]**
- The backward-must-match-forward warning is another reason for dropout 0: checkpointing reruns each block during backward, and a fresh dropout mask on the rerun would differ from the forward pass unless the RNG state is restored. **[inference; `preserve_rng_state` behaviour not re-read]**
- The blocks are reached through lambdas that capture each `layer` object, and the wrapper replaces attributes inside the block, not the block itself, so injection needs no change to `forward`. **[repo + inference]**
- Compute: each block's forward runs twice per update (once forward, once recomputed in backward) with or without LoRA, so do not expect the full "two thirds of the FLOPs" saving in seconds per step. **[inference]**

### Gaps
- Not executed locally. The claim that block-0 adapters receive gradients with a non-grad input rests on the documentation sentence above and must be confirmed by test 2 in section 8.

---

## 6. Implementation patterns in plain PyTorch

### Takeaway
Use a `LoRALinear` wrapper module that holds the frozen `nn.Linear` and two float32 parameters, swapped in with `setattr` after the pretrained weights are loaded. Give the optimizer only the adapter parameters, save only keys containing `lora_`, keep adapters unmerged during training (including rollouts), and merge only for a final export, in float32.

### Cited Findings
- loralib: `Linear` subclasses `nn.Linear` and adds `lora_A`, `lora_B`; `mark_only_lora_as_trainable` sets `requires_grad = False` for every parameter whose name lacks `lora_`; `lora_state_dict` returns `{k: v for k in state_dict if 'lora_' in k}`. **[source]** — [loralib/layers.py](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py); [loralib/utils.py](https://github.com/microsoft/LoRA/blob/main/loralib/utils.py)
- minLoRA: built on `torch.nn.utils.parametrize`; a `LoRAParametrization` module holds `lora_A`/`lora_B`, scales by `lora_alpha / rank`, defaults to rank 4 on `nn.Linear` weights, and provides `add_lora`, `add_lora_by_name`, `remove_lora`, `merge_lora`, plus enable/disable toggles. **[source]** — [minLoRA model.py](https://github.com/cccntu/minLoRA/blob/main/minlora/model.py)
- Parametrize mechanics: the original tensor moves to `module.parametrizations.weight.original`; "This property computes parametrization(weight) every time we request layer.weight"; caching is available through `parametrize.cached()`; the `unsafe` flag "denotes whether the parametrization may change the dtype and shape of the tensor". **[doc]** — [parametrizations tutorial](https://docs.pytorch.org/tutorials/intermediate/parametrizations.html); [register_parametrization, 2.6](https://docs.pytorch.org/docs/2.6/generated/torch.nn.utils.parametrize.register_parametrization.html)
- Raschka's article shows the core as pseudo-code: A from `kaiming_uniform_(a=sqrt(5))`, B zeros, `h += x @ (W_A @ W_B) * alpha`, "we keep the original weight W frozen and only train the new matrices". It points to the Lit-LLaMA script and his `low-rank-adaptation-blog` repo for full code. **[blog]** — [Raschka, LLM finetuning with LoRA](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html)
- PEFT merge: adds the delta in place (`base_layer.weight.data += delta_weight`), with a `safe_merge` path that clones and checks `torch.isfinite`; on CPU it computes half-precision deltas in fp32 first. **[source]** — [PEFT layer.py](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py)
- ThinkForge loading: `from_pretrained` builds the model under `torch.device("meta")` and calls `load_state_dict(weights, strict=True, assign=True)`. **[repo]** — `C:\Users\anilk\Downloads\ThinkForge\qwen2_model.py` lines 334–346
- ThinkForge optimizer and clipping both iterate `model.parameters()` (`train.py` lines 95–96, `thinkForge.py` lines 216–218). **[repo]**
- ThinkForge generation calls `model.inference` once per token under `torch.no_grad` and autocast, writing K and V into a cache (`thinkForge.py` lines 55–62; `qwen2_model.py` lines 134–145). **[repo]**

### Inferences

**Pattern choice**
- Wrapper module (recommended): explicit, easy to test, computes `B(Ax)` on activations so it never builds a full-size matrix. Cost: state_dict keys change from `...q_proj.weight` to `...q_proj.base.weight`.
- Subclassing `nn.Linear` as loralib does keeps key names but needs the weights copied into new modules, which is awkward with `assign=True` loading.
- `parametrize`: keeps the forward code untouched but rebuilds `W0 + sBA` at full size on every weight access (252 matrices per forward, again on checkpoint recompute), promotes bfloat16 + float32 to a float32 full-size temporary (about 90 MB for each 2048×11008 matrix), needs `unsafe=True` or matching dtypes, and also renames keys. Poor fit here.
- Functional injection (passing A and B into the forward call) would mean editing `Attention.forward` and `FeedForward.forward`; more intrusive with no benefit.
All four bullets are **[inference]** from the cited mechanics.

**Order of operations (repo-specific)**
- Inject after `Transformer.from_pretrained(...)`. Injecting before would fail twice: `strict=True` would reject the missing `lora_` keys and the renamed base keys, and the meta-device construction would leave the adapters without storage. **[repo + inference]**
- Freeze first (`requires_grad_(False)` on every parameter), then wrap, so adapters are the only trainable tensors.

**Reference snippet (unrun)**

```python
import math, torch
import torch.nn.functional as F
from torch import nn

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj")

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r, self.scaling = r, alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        # under autocast both linears run in the autocast dtype
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return out + self.scaling * delta.to(out.dtype)

def inject_lora(model, r, alpha, targets=LORA_TARGETS):
    for p in model.parameters():
        p.requires_grad_(False)
    for block in model.layers:
        for parent in (block.self_attn, block.mlp):
            for name in targets:
                if hasattr(parent, name):
                    setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha))

def lora_parameters(model):
    return [p for n, p in model.named_parameters() if "lora_" in n]

def lora_state_dict(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}

def load_lora_state_dict(model, sd):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all("lora_" not in k for k in missing)
```

**Optimizer, clipping, weight decay**
- Pass `lora_parameters(model)` to the optimizer and to `clip_grad_norm_`. Passing `model.parameters()` would still work because both skip parameters with no gradient (verified for the repo's optimizer at `optimizer.py` line 58; for stock AdamW and `clip_grad_norm_` this is **[recalled, unverified]**), but the explicit list is clearer and makes the logged grad norm unambiguous.
- Weight decay: keep 0, matching the repo and the TRL setup. Decay on A and B pulls ΔW toward zero, i.e. toward the base model, which is a different regulariser from decay in full fine-tuning; Unsloth uses 0.1, the Thinking Machines post does not discuss it. If tried, treat it as its own ablation. **[inference]**
- Save the config (r, alpha, target list, base model name) next to the adapter file; the tensors alone do not record alpha.
- Replace `torch.save(model.state_dict(), ...)` at `train.py` line 188 with the adapter dict in the LoRA arm.

**Merging**

```python
@torch.no_grad()
def merged_weight(m: LoRALinear, dtype=torch.float32):
    delta = (m.lora_B @ m.lora_A) * m.scaling      # float32, shape (out, in)
    return (m.base.weight.to(torch.float32) + delta).to(dtype)
```

- `nn.Linear.weight` is (out, in) and `B @ A` is (out, in), so no transpose is needed (loralib's `fan_in_fan_out` flag exists for GPT-2's Conv1D only). **[source + inference]**
- Precision loss when merging into bfloat16: the delta is added to a weight whose spacing is about 0.4–0.8% of its magnitude. For a weight near 0.02 the spacing is 2^−13 ≈ 1.2e-4, so delta entries below about 6e-5 vanish and larger ones are quantised to multiples of 1.2e-4. For a lightly trained low-rank adapter this can erase a large share of the update. **[computed; adapter delta magnitudes for this task are unmeasured]**
- Merge-then-unmerge in bfloat16 does not restore the original weights, and the error accumulates if repeated every step. **[inference]**
- For export: merge in float32 and either save float32 weights (about 12.3 GB) or keep the adapter file separate and apply it at load time. If a bfloat16 merged model is required, evaluate it explicitly, because it is a slightly different policy. **[inference]**

**Merged or unmerged during training rollouts**
- Use unmerged. The policy that samples is then exactly the policy being differentiated (same weights, same autocast path), which GRPO's on-policy gradient assumes; ThinkForge's objective has no importance-sampling ratio to absorb a mismatch (`thinkForge.py` lines 198–212). **[repo + inference]**
- Cost of unmerged generation: 7 adapted linears × 36 blocks = 252 wrappers, so 504 extra small matmuls plus 252 adds per generated token. In FLOP terms it is small: r(in+out)/(in·out) is about 0.5% at r = 8 and 1.9% at r = 32, averaged over the block. In wall-clock terms the token loop is dominated by per-op overhead at sequence length 1, so the slowdown may be noticeably larger than the FLOP ratio. I found no measurement; time it. **[computed FLOP ratio; inference on wall-clock]**
- If the slowdown is unacceptable, the safe speed-up is a second, temporary set of merged weights used only inside `rollout` and rebuilt from the pristine base each step. That costs about 5.5 GB of extra GPU memory in bfloat16 (2.77B adapted weights × 2 B), inherits the bfloat16 merge error above, and makes rollouts slightly off-policy. Not recommended for phase 1. **[computed + inference]**

### Gaps
- nanoGPT LoRA forks and Raschka's from-scratch repo/notebook were not read; only his blog article was. I cannot confirm their exact class layout.
- No published measurement of unmerged-LoRA overhead in a token-by-token KV-cache loop was found.
- The minLoRA and loralib files were relayed as summaries, not verbatim listings.

---

## 7. Tied embeddings and layers that should not be adapted

### Takeaway
Freeze and leave unadapted: the token embedding (which is also the output head), all RMSNorm weights, and the q/k/v biases. Adapt only the seven `nn.Linear` weights per block.

### Cited Findings
- The output projection is `x @ self.embed_tokens.weight.T` when `tie_word_embeddings` is true; a separate `lm_head` exists only when it is false. **[repo]** — `C:\Users\anilk\Downloads\ThinkForge\qwen2_model.py` lines 243–250
- `RMSNorm.weight` is a single vector per norm; there are 2 per block plus a final one. **[repo]** — `qwen2_model.py` lines 36–50, 187–188, 242
- q_proj, k_proj and v_proj have biases; o_proj and the MLP layers do not. **[repo]** — `qwen2_model.py` lines 81–100, 166–168
- loralib's default is `bias='none'` (biases frozen); options `'all'` and `'lora_only'` exist. **[source]** — [loralib/utils.py](https://github.com/microsoft/LoRA/blob/main/loralib/utils.py)
- TRL and Unsloth both target only the linear projection layers; Unsloth lists exactly the seven names used in this repo. **[doc] / [secondary]** — [TRL](https://huggingface.co/docs/trl/main/en/lora_without_regret); [HF LLM course ch. 12.6](https://huggingface.co/learn/llm-course/en/chapter12/6)
- minLoRA notes its embedding parametrization uses a swapped layout that "allows us to tie the weights between linear layers and embeddings". **[source]** — [minLoRA model.py](https://github.com/cccntu/minLoRA/blob/main/minlora/model.py)

### Inferences
- A low-rank adapter on the embedding would change the input lookup and the output logits together because of the tie, and a rank-r adapter on a 151,936 × 2048 matrix adds 153,984 × r parameters (more than two full blocks of adapters at the same rank) for a 3–4 token arithmetic task that needs no new vocabulary. Skip it. **[computed + inference]**
- PEFT's `"all-linear"` excludes the output layer, and in this model the head is not an `nn.Linear` at all, so the hand-written "seven names per block" list matches what TRL's `all-linear` would adapt on Qwen2.5. **[inference; PEFT's exclusion rule is recalled, unverified]**
- Norm weights (2048 × 73 = 149,504 values) and biases (2,560 per block) are tiny. Training them would add little capacity but would have to be bfloat16 or converted, bringing back the rounding issue, and would complicate the adapter file. Keep them frozen. **[computed + inference]**
- The parameter-count test should assert that the set of trainable names is exactly the `lora_A`/`lora_B` names, which also proves the embedding, norms and biases are frozen.

### Gaps
- No source measured the effect of training norms or biases alongside LoRA under GRPO.

---

## 8. Verification without a GPU

### Takeaway
Five small pytest tests on a two-layer random model in float32 cover the listed properties. Two details matter: at initialisation `lora_A`'s gradient is exactly zero (so test for non-None, and for non-zero only on `lora_B`), and tests 3 and 4 must randomise `lora_B` first or they pass trivially.

### Cited Findings
- `Transformer(params, device)` can be built directly from a `Qwen2Config` without loading weights; the training path is `model.forward(tokens)` and the generation path is `model.inference(tokens, start_pos)` after `init_kv_cache`. **[repo]** — `C:\Users\anilk\Downloads\ThinkForge\qwen2_model.py` lines 227–304
- The training path uses `scaled_dot_product_attention(..., enable_gqa=True)` and non-reentrant checkpointing, so a CPU test of `forward` exercises the same checkpoint behaviour as training. **[repo]** — `qwen2_model.py` lines 148–154, 263–265
- CPU autocast supports bfloat16 for `linear`, `mm`, `bmm`, `addmm` and `scaled_dot_product_attention`. **[doc]** — [PyTorch 2.6 AMP](https://docs.pytorch.org/docs/2.6/amp.html)
- `load_state_dict(strict=False)` plus a filter on `lora_` keys is the loralib-documented way to save and restore adapters. **[source]** — [loralib/utils.py](https://github.com/microsoft/LoRA/blob/main/loralib/utils.py)

### Inferences

Why `lora_A` has zero gradient at init: the output depends on A only through `B·A`, and B is zero, so dL/dA = Bᵀ(…) = 0, while dL/dB is generally non-zero. After the first optimizer step B is non-zero and A starts to move. **[computed]**

Reference tests (unrun; put them in a test file outside the model code and keep the tiny config in a fixture):

```python
import copy, torch, pytest
from qwen2_model import Qwen2Config, Transformer
# from lora import LoRALinear, inject_lora, lora_parameters, lora_state_dict, \
#                  load_lora_state_dict, merged_weight

CPU = torch.device("cpu")

def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                      num_key_value_heads=2, num_hidden_layers=2, vocab_size=100)
    return Transformer(cfg, CPU).float(), cfg

def randomise_B(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.data.copy_(torch.randn(p.shape, generator=g) * 0.05)

TOK = torch.randint(0, 100, (2, 12), generator=torch.Generator().manual_seed(3))

def test_identity_at_init():
    base, _ = tiny(); ref = base(TOK).detach()
    inject_lora(base, r=4, alpha=32)
    assert torch.equal(base(TOK), ref)          # B == 0, so exact

def test_only_adapters_get_grad():
    m, _ = tiny(); inject_lora(m, r=4, alpha=32)
    m(TOK).logsumexp(-1).sum().backward()       # goes through checkpoint_sequential
    for n, p in m.named_parameters():
        if "lora_" in n:
            assert p.requires_grad and p.grad is not None, n
            if "lora_B" in n:
                assert p.grad.abs().sum() > 0, n   # includes block 0
        else:
            assert not p.requires_grad and p.grad is None, n

def test_merged_matches_unmerged():
    m, _ = tiny(); inject_lora(m, r=4, alpha=32); randomise_B(m)
    ref = m(TOK).detach()
    for mod in list(m.modules()):
        if isinstance(mod, LoRALinear):
            mod.base.weight.data.copy_(merged_weight(mod))
            mod.lora_B.data.zero_()
    assert torch.allclose(m(TOK), ref, atol=1e-5, rtol=1e-4)

def test_save_load_roundtrip(tmp_path):
    a, _ = tiny(); inject_lora(a, r=4, alpha=32); randomise_B(a)
    torch.save(lora_state_dict(a), tmp_path / "lora.pt")
    b, _ = tiny(); inject_lora(b, r=4, alpha=32)       # same base seed
    load_lora_state_dict(b, torch.load(tmp_path / "lora.pt", weights_only=True))
    assert torch.equal(a(TOK), b(TOK))
    assert all("lora_" in k for k in torch.load(tmp_path / "lora.pt", weights_only=True))

@pytest.mark.parametrize("r", [1, 8, 16, 32])
def test_param_count(r):
    m, cfg = tiny(); inject_lora(m, r=r, alpha=32)
    h, i = cfg.hidden_size, cfg.intermediate_size
    kv = cfg.num_key_value_heads * (h // cfg.num_attention_heads)
    per_block = (h + h) + 2 * (h + kv) + (h + h) + 3 * (h + i)
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n == r * per_block * cfg.num_hidden_layers
    # the same formula with the real config must give 1,870,848 * r
```

Further checks worth adding:
- A pure-arithmetic test that the formula with (2048, 11008, 16 heads, 2 KV heads, 36 layers) returns 1,870,848 × r. It needs no model. **[computed]**
- Generation path: after `init_kv_cache`, feed the same tokens through `inference` one position at a time and compare the last-token logits with `forward`, before and after injection. This catches a wrapper that works in training but breaks the cached path. **[inference]**
- Dtype test: convert the tiny base to bfloat16 before injection, run `forward` inside `torch.autocast("cpu", dtype=torch.bfloat16)`, and assert that the logits are bfloat16, that `lora_A.dtype` and `lora_A.grad.dtype` are float32, and that base weights are bit-identical after one optimizer step. Use loose tolerances; bfloat16 on CPU is slow but fine at this size. **[inference]**
- Bfloat16 merge demonstration: repeat test 3 with a bfloat16 base and report the max logit difference instead of asserting a tight bound; it shows the precision loss from section 6. **[inference]**
- One optimizer step test: after `opt.step()`, `lora_B` changed, `lora_A` unchanged on the very first step (zero gradient gives a zero Adam update), every base tensor identical to a saved copy. **[inference]**

Possible snags, none checked by running:
- `Qwen2RotaryEmbedding.__init__` enters `torch.autocast(device_type="cpu", dtype=torch.float32)` (`qwen2_model.py` line 207). CPU autocast may emit a warning for float32 and disable itself; that would be harmless. **[unverified]**
- `enable_gqa` in `scaled_dot_product_attention` needs a recent PyTorch (2.5 or later, **recalled, unverified**); 2.6 satisfies it.
- `train.py` calls `torch.set_default_device`; tests should not import `train.py`.
- A fresh `Transformer` has random float32 weights, so `.float()` in the fixture is a no-op kept for clarity.

### Gaps
- None of these tests were executed; PyTorch is not installed in the laptop's default Python and the brief forbids installing into the repo. A separate virtual environment with CPU-only PyTorch 2.6 is needed to run them.

---

## 9. Designing a fair LoRA versus full fine-tuning comparison

### Takeaway
Tune the learning rate separately for each arm on the same short budget, then run both with identical data order, rollout settings, seeds and evaluation, and report eval accuracy, peak GPU memory per phase, seconds per step per phase and checkpoint size. State clearly that the full fine-tuning arm trains bfloat16 weights directly, because that handicaps it independently of LoRA.

### Cited Findings
- The best LoRA learning rate is about 10x the best full fine-tuning rate, so sharing one LR between arms is unfair to one of them. **[blog]** — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- TRL's comparison used 1e-5 for LoRA and 1e-6 for full fine-tuning on the same model, data and step count, and reported reward curves and memory. **[doc]** — [TRL](https://huggingface.co/docs/trl/main/en/lora_without_regret)
- Tina found a non-monotonic effect of both rank and LR within a narrow range (rank 16 best of 4–64; 1e-6 best of 5e-7 to 5e-6), with differences of 1–2 points. **[paper]** — [Tina](https://arxiv.org/html/2504.15777v1)
- 2504.20834 warns its GRPO-under-LoRA failure may reflect a need for "more extensive hyperparameter exploration". **[paper]** — [arXiv 2504.20834](https://arxiv.org/html/2504.20834)
- Training bf16 parameters without an fp32 master "freezes 36-99% of coordinates". **[abstract]** — [arXiv 2610.37719](https://arxiv.org/abs/2610.37719)
- ThinkForge already logs step duration after `torch.cuda.synchronize()` (`train.py` lines 132–135), evaluates on 128 test items with one sample each (`train.py` lines 22–53, `config.yaml` `test_size: 128`), seeds once with 1337, and calls `torch.cuda.empty_cache()` at the end of each rollout (`thinkForge.py` line 81). **[repo]**

### Inferences
- Learning rates: sweep each arm over three values for a short fixed budget (for example 50–100 steps): full fine-tuning {3e-6, 1e-5, 3e-5}, LoRA {1e-5, 3e-5, 1e-4}. Pick per arm by eval success, then run the full 500 steps. Report the sweep, not only the winners. **[inference]**
- Hold fixed across arms: base checkpoint, seed and therefore question order, 32 questions × 8 answers per step, max_gen_len, micro-batch size, clip threshold, betas, weight decay 0, number of steps, eval set and eval interval. Rollout count is then equal by construction (500 × 256 = 128,000 episodes per arm). **[computed + inference]**
- The precision confound: the full arm updates bfloat16 weights at LR 1e-5, where weights with |w| ≥ about 0.004 cannot move in a single step (section 4), while the LoRA arm updates float32 adapters. A LoRA "win" could partly be a precision win. Options: (a) report the baseline as-is and label it "GRPO-Zero default, bfloat16 weights"; (b) add a third arm with float32 master weights under bfloat16 autocast if memory allows (weights 12.3 GB + gradients 12.3 GB + AdamW 24.7 GB = 49.4 GB in float32, which does not fit a 24–48 GB card without moving optimizer state to the CPU via `memory_efficient_adamw: true`). At minimum, log how many base weights actually changed after N steps in the full arm. **[computed + inference]**
- Statistical resolution: with 128 eval items the standard error of a success rate near 50% is sqrt(0.25/128) ≈ 4.4 points, so a single-seed gap under roughly 9–12 points is not evidence of a difference. Use at least 3 seeds per arm if affordable, or average the last several evals, and report the spread. **[computed]**
- Metrics and how to take them:
  - Accuracy: eval success rate on the fixed 128 items at matched steps, plus the training reward curve against both steps and wall-clock.
  - Peak memory: call `torch.cuda.reset_peak_memory_stats()` before each phase and read `torch.cuda.max_memory_allocated()` after rollout and after update separately. Rollout peak will be nearly identical between arms; the update peak is where LoRA should differ. Also record `torch.cuda.max_memory_reserved()`, since that is what determines whether a run fits. **[inference; function names recalled, not re-read in docs]**
  - Seconds per step: split into rollout seconds and update seconds, each bracketed by `torch.cuda.synchronize()`. Expect LoRA rollouts to be slower (unmerged adapters) and LoRA updates to be somewhat faster; the total could go either way. **[inference]**
  - Checkpoint size: `os.path.getsize` on the saved file; expected about 6.17 GB against 7.5–240 MB (section 3).
  - Trainable parameter count and the pre-clip gradient norm per step, to show whether clipping at 1.0 is active in each arm.
- Record the memory setting used for the full arm (`memory_efficient_adamw` on or off). It changes both the memory and the time result for that arm, so the comparison is only meaningful with it stated. **[repo + inference]**
- Keep the merged-weights question out of the main comparison: evaluate the LoRA arm unmerged, and report a merged-bfloat16 eval as a separate line if wanted.

### Gaps
- No published LoRA versus full fine-tuning result exists for this exact task and model, so there is no expected effect size to plan seeds against.
- Whether the bfloat16 baseline is in fact substantially frozen at LR 1e-5 on Qwen2.5-3B is a prediction from arithmetic and one abstract, not a measurement.
- The 256-episode batch may disadvantage LoRA per the Thinking Machines batch-size finding; whether to add a smaller-batch arm is an open design choice.

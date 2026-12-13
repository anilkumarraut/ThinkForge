# Engine and systems engineering directions for a from-scratch LLM RL trainer (state: December 2026)

Verification labels used on every finding:
- **[F]** = I fetched and read the cited page in this session.
- **[S]** = taken from a search-result summary only; the page itself was not opened. Treat as unverified until re-checked.
- Anything in an "Inferences" list is my own reasoning or arithmetic, not a sourced fact.

Standing caveats:
- No source I found gives person-hour figures for any of these directions. Every hour figure below is my own rough estimate and sits in an Inferences list.
- I did not read or run the ThinkForge code. Statements about it (1,200 lines, 256 rollouts x 1,024 tokens, 70-86 s/step, bfloat16) come from the task brief.
- Almost all published speedups are for batch size 1 or for multi-user serving. I found no measurement for the exact ThinkForge regime (a fixed batch of a few hundred same-prompt rollouts on one GPU).

## 1. Rollout/generation throughput: what engines do that a naive batched KV-cache loop does not

### Takeaway
The best-documented cheap win is making the decode step static and compiling it (PyTorch's gpt-fast: 25.5 to 107 tok/s, 4.2x, at batch size 1 on a 7B model), but that gain comes from removing CPU overhead and will be smaller at batch 256, where the GPU is already busy. The engine features most specific to GRPO (dropping finished rollouts from the batch and storing each question's prompt KV once for its whole group) are well described by vLLM and ExLlamaV2, but neither publishes a number for this workload, so the result would have to be measured.

### Cited Findings

Compile, static cache, CUDA graphs
- [F] gpt-fast (PyTorch team, Llama-7B, A100-80GB, batch size 1): naive implementation 25.5 tok/s; torch.compile plus static KV cache 107.0 tok/s; plus int8 weight-only quantization 157.4 tok/s; plus int4 with GPTQ 202.1 tok/s; all combined including speculative decoding 244.7 tok/s. — [PyTorch blog](https://pytorch.org/blog/accelerating-generative-ai-2/)
- [F] The baseline was "heavily CPU overhead bound"; `torch.compile(decode_one_token, mode="reduce-overhead", fullgraph=True)` fixes that mainly through CUDA graphs. The post says all its benchmarks focus on latency "i.e. batch size=1". — [PyTorch blog](https://pytorch.org/blog/accelerating-generative-ai-2/)
- [F] A static KV cache means allocating the maximum size once and masking unused entries; a growing cache costs reallocation plus copy each step and blocks CUDA graphs. Prefill and decode must be compiled separately because prompt length varies. — [PyTorch blog](https://pytorch.org/blog/accelerating-generative-ai-2/)
- [F] At 107 tok/s the 7B fp16 model reached 72% of the A100's theoretical memory bandwidth (2 TB/s), so at batch size 1 decoding is memory-bandwidth bound and further gains need fewer bytes per weight. — [PyTorch blog](https://pytorch.org/blog/accelerating-generative-ai-2/)
- [F] gpt-fast size: model.py 244 lines, generate.py 371 lines, tp.py 151 lines, 766 lines total for fast inference, speculative decoding and tensor parallelism. — [PyTorch blog](https://pytorch.org/blog/accelerating-generative-ai-2/)
- [F] A from-scratch Qwen3 0.6B in plain PyTorch on an A100: 25 tok/s and 1.49 GB uncompiled, 101 tok/s and 1.99 GB compiled (4x). The card does not say whether this row uses the KV-cache variant. — [rasbt/qwen3-from-scratch](https://huggingface.co/rasbt/qwen3-from-scratch)
- [S] Hugging Face docs: static cache plus torch.compile gives "up to a 4x speed up" in the forward pass for a 7B model on an A100; the forward pass is only part of generate(), and larger models gain less. — [HF llm_optims docs](https://huggingface.co/docs/transformers/v4.44.2/en/llm_optims)

Paged KV cache, continuous batching, prefix sharing
- [F] vLLM/PagedAttention abstract: KV memory "can be significantly wasted by fragmentation and redundant duplication"; paging gives "near-zero waste" and "flexible sharing of KV cache within and across requests"; throughput improves 2-4x at the same latency versus FasterTransformer and Orca. — [arXiv 2309.06180](https://arxiv.org/abs/2309.06180)
- [S] The 2-4x is an end-to-end serving result, larger with longer sequences and bigger models; it is not a separate measurement of continuous batching. — [arXiv 2309.06180](https://arxiv.org/abs/2309.06180)
- [S] A 2024 evaluation found vLLM averaging 6.47x the throughput of Hugging Face pipelines on the same hardware (a weaker baseline than the paper's). — [arXiv 2408.01050](https://arxiv.org/pdf/2408.01050)
- [S] vLLM prefix caching: each KV block is identified by a hash of its tokens plus all preceding tokens; blocks with equal hashes map to one physical block with a reference count; only full blocks are cached. The paper describes mapping a shared prefix to cached blocks with the last block copy-on-write. — [vLLM docs](https://docs.vllm.ai/en/stable/design/prefix_caching/); [arXiv 2309.06180](https://arxiv.org/pdf/2309.06180)
- [F] ExLlamaV2 dynamic generator (single-developer engine): fixed 256-token pages addressed through a block index, so sequences join and leave the batch without reshaping the cache; a finished job frees its pages and the next queued job starts; sequences sharing a prefix point at the same pages, saving prefill time and VRAM; batch size is whatever fits (100 prompts may run as 100 or as 17). — [ExLlamaV2 doc/dynamic.md](https://raw.githubusercontent.com/turboderp-org/exllamav2/master/doc/dynamic.md)
- [F] The ExLlamaV2 document gives no benchmark numbers ("may come in a future update"). — [ExLlamaV2 doc/dynamic.md](https://raw.githubusercontent.com/turboderp-org/exllamav2/master/doc/dynamic.md)
- [S] ExLlamaV2's paged attention relies on Flash Attention 2.5.7+; the repo is archived, with development moved to ExLlamaV3. — [ExLlamaV2 README](https://raw.githubusercontent.com/turboderp-org/exllamav2/master/README.md)

Speculative decoding
- [F] gpt-fast: about 50 lines of PyTorch; output distribution is unchanged; speedup depends on draft/target agreement: 2x for CodeLlama-34B with CodeLlama-7B, about 1.3x for Llama-7B with TinyLlama-1B. — [PyTorch blog](https://pytorch.org/blog/accelerating-generative-ai-2/)

Batch-scale and cross-engine numbers
- [S] vllm-mlx on Apple Silicon, Qwen3-0.6B: 441 tok/s for one request, 1,642 tok/s aggregate at 16 concurrent requests (3.7x from batching). — [arXiv 2601.19139](https://arxiv.org/pdf/2601.19139)
- [S] Red Hat, single H200, Llama-3.1-8B: vLLM and llama.cpp are about even at concurrency 1; vLLM's aggregate tok/s grows with load while llama.cpp's stays roughly flat. Absolute numbers were not in the snippet. — [Red Hat Developer](https://developers.redhat.com/articles/2025/09/30/vllm-or-llamacpp-choosing-right-llm-inference-engine-your-use-case)
- [F] Unsloth's RL stack reports its custom torch.compile flags make vLLM rollouts about 10% faster and cut compile time from about 2 minutes to under 40 seconds. — [Unsloth memory-efficient RL](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl)

Baseline being improved
- [F] GRPO-Zero: Qwen2.5-3B-Instruct, no transformers or vLLM, default config for one A40 48GB "for a few hours" (about $0.44/hour on RunPod), a 24GB config that offloads the optimizer to CPU. The README states no step time, batch size or accuracy results. — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)

### Inferences
- KV size for Qwen2.5-3B from its config (36 layers, 2 KV heads, head dim 2048/16 = 128, bf16): 36 x 2 x 2 x 128 x 2 bytes = about 36.9 KB per token per sequence. 256 rollouts x 1,024 generated tokens is about 9.7 GB before prompts. Sharing one prompt KV across a question's group therefore saves prefill compute but little memory unless prompts are long relative to 1,024 generated tokens.
- At batch 256 each decode step is a real matrix-matrix product, not the matrix-vector case that made batch-size-1 decoding overhead bound. Expect torch.compile/CUDA-graph gains well below 4x; the only batch-scale compile figure I found is Unsloth's roughly 10%.
- The likeliest large win for GRPO is compaction: once rollouts hit end-of-sequence, a fixed 256-wide batch keeps paying for them until the longest finishes. The saving equals 1 minus (mean length / max length), so it depends entirely on ThinkForge's length distribution, which should be logged first.
- Speculative decoding is a poor fit: a 0.5B draft for a 3B target resembles the weak 1.3x pairing, per-sequence acceptance lengths differ across a batch, and batched throughput is not latency bound.
- My effort estimates (unsourced): static cache plus compiled decode step, 20-40 hours; finished-sequence compaction, 15-30 hours; prompt-KV sharing per question, 15-30 hours; full paged cache with block table and refill queue, 80-150 hours.
- Measurable outputs: tokens/s and seconds per step before and after each change, on the same GPU, with a bit-exactness test against the unoptimized path under a fixed seed.

### Gaps
- No published speedup for removing finished sequences or for prefix sharing in a group-of-N sampling workload.
- How vLLM handles `n > 1` completions with respect to prefix sharing was not confirmed.
- No llama.cpp or TGI numbers were verified from a primary source; TGI was not researched.
- The 70-86 s/step split between generation and training is from the brief, not profiled.

## 2. Quantization written by hand (int8/int4, GPTQ, AWQ, NF4, QLoRA) and its use in RL

### Takeaway
Training LoRA adapters on a 4-bit frozen base is standard, and GRPO on a 4-bit base is shipped in Unsloth notebooks that run on a free T4, so the technique is known; what I could not find is a controlled result showing that quantized rollouts match full-precision rollouts in final reward. For a 3B model the weight saving is about 6 GB down to roughly 2-3.5 GB, which matters on 16 GB cards but not on 48 GB.

### Cited Findings
- [F] QLoRA: 16-bit fine-tuning of a 65B model needs more than 780 GB; QLoRA fits it under 48 GB. Deployed 4-bit footprints: 7B 5 GB, 13B 10 GB, 33B 21 GB, 65B 41 GB. — [QLoRA paper](https://ar5iv.labs.arxiv.org/html/2305.14314)
- [F] QLoRA stores weights in 4-bit and dequantizes to bfloat16 for computation. Double quantization saves 0.373 bits per parameter (about 3 GB at 65B). — [QLoRA paper](https://ar5iv.labs.arxiv.org/html/2305.14314)
- [F] NF4 versus plain 4-bit float: Pile Common Crawl perplexity 27.41 (NF4 + DQ) versus 29.48 and 31.07 for the two Float4 variants; mean 5-shot MMLU 53.1 versus 52.2. — [QLoRA paper](https://ar5iv.labs.arxiv.org/html/2305.14314)
- [F] Speed from quantization requires fused kernels: in gpt-fast, int8 without torch.compile was "much worse than even the fp16 performance", while compiled int8 gave +50% (107 to 157.4 tok/s) at batch size 1; int4 needed handwritten CUDA kernels because torch.compile could not generate them. — [PyTorch blog](https://pytorch.org/blog/accelerating-generative-ai-2/)
- [F] gpt-fast found int8 weight-only had "no perceptible accuracy degradation" while int4 did; mitigations were group size 32 and GPTQ calibration. — [PyTorch blog](https://pytorch.org/blog/accelerating-generative-ai-2/)
- [F] An individual's Triton W4A16 kernel: 1.2-1.3x versus FP16 in decode with 4x less weight memory; his int8 GEMM was about 1.0x (memory saving only). — [bassrehab/triton-kernels](https://github.com/bassrehab/triton-kernels)
- [S] Llama-3 8B WikiText-2 perplexity: FP16 6.1, GPTQ int4 6.5, AWQ int4 6.6, round-to-nearest 6.9. — [any4 paper](https://arxiv.org/pdf/2507.04610)
- [S] AWQ needed about a tenth of GPTQ's calibration data (16 versus 192 sequences) and was more robust to calibration shift; its TinyChat runtime reports up to 3.1x speedup on VILA-7B. — [AWQ paper](https://arxiv.org/pdf/2306.00978)
- [S] One broad evaluation reports that in smaller LLMs 4-bit quantization "can lead to significant accuracy drops, especially with GPTQ". — [arXiv 2409.11055](https://arxiv.org/html/2409.11055v1)
- [S] Unsloth's requirements table lists a 3B model at 3.5 GB for 4-bit QLoRA and 8 GB for 16-bit LoRA, as minimums. — [Unsloth requirements](https://www.unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements)
- [F] Hugging Face course GRPO exercise: `google/gemma-3-1b-it`, `load_in_4bit=True` together with `fast_inference=True`, LoRA rank 32, max_seq_length 1024, num_generations 6, 250 steps, stated to run on a free Colab T4. No quantitative result; "it can take 150-200 steps before you start seeing improvements". — [HF LLM course ch. 12.6](https://huggingface.co/learn/llm-course/en/chapter12/6)
- [S] A community write-up reports SFT then GRPO on Qwen2.5-1.5B fitting a T4 under 4-bit; a community Qwen3-4B GSM8K adapter was trained with GRPO on an NF4 base (its model card has placeholder sections). — [HF discussion](https://huggingface.co/priyaaaaaasharmaaaaa/trial1/discussions/1); [tahamajs adapter](https://huggingface.co/tahamajs/Qwen3-4b-gsm8k-Qlora-GRPO)

### Inferences
- Qwen2.5-3B in bf16 is roughly 6 GB of weights. Scaling QLoRA's measured 7B base (5,048 MB) linearly gives about 2.2 GB at 3B; Unsloth's 3.5 GB minimum includes training overhead. Realistic saving: 2.5-4 GB.
- In the 256-rollout regime, memory is dominated by KV cache (about 10 GB, section 1) and training activations, not weights, so quantization is a enabler for 16 GB hardware rather than a general speedup.
- Hand-writing round-to-nearest int8/int4 with per-group scales plus a dequantize-then-matmul forward is small (my estimate 20-40 hours). GPTQ with Hessian calibration is larger (60-100 hours). A fused int4 kernel that is actually faster than bf16 at large batch is the hard part and may not be achievable in Triton.
- Sampling from the quantized base plus live LoRA keeps rollouts on-policy, because the trained policy is exactly that model. Quantizing only the rollout copy while training a full-precision model would make rollouts off-policy.
- Measurable outputs: peak VRAM, tok/s, perplexity delta versus bf16, and final task reward for bf16 versus int8 versus int4 base at equal steps.

### Gaps
- No controlled comparison of GRPO outcomes with quantized versus full-precision rollouts.
- The Unsloth page does not state what precision vLLM generates at when `load_in_4bit` is set.
- GPTQ's own speedup claims (3.24x on A6000, 4.5x on A100, relayed by a survey) were not checked against the paper.

## 3. Hand-written kernels (Triton, raw CUDA)

### Takeaway
Individuals do publish fused Triton kernels with 6-8x single-operation speedups for RMSNorm, but the one end-to-end measurement I found showed those gains vanishing (0.999x) because the model was limited by kernel launch count, not arithmetic. For ThinkForge this is mostly educational unless a profile shows a specific operation dominating.

### Cited Findings
- [F] A solo developer's Triton library on an A100-40GB (hidden 4096, FFN 11008, seq 2048): RMSNorm 0.30 ms to 0.04 ms (8.1x, 11% to 88% of peak bandwidth); fused RMSNorm + residual 6.0x; fused SwiGLU 1.6x; int8 GEMM about 1.0x. No end-to-end result, no attention kernel, labelled "not production-ready". — [bassrehab/triton-kernels](https://github.com/bassrehab/triton-kernels)
- [F] A 2026 paper on three MoE models: fused Triton kernels were 5.6-9.0x faster in isolation but 0.999x end to end against a measured 1.07x ceiling, because the forward pass is dominated by about a thousand kernel launches. Removing all 23 torch.compile graph breaks made the model about three times slower. — [arXiv 2608.26612](https://arxiv.org/abs/2608.26612)
- [S] The same paper reportedly found a Triton launch from Python costs more host time than the PyTorch launches it replaces, so fusion helps only inside CUDA graphs. — [arXiv 2608.26612](https://arxiv.org/pdf/2608.26612)
- [F] torch.compile already emits Triton kernels; at batch size 1 its generated matrix-vector kernels beat cuBLAS and FlashAttention2 in gpt-fast's decoding benchmark. — [PyTorch blog](https://pytorch.org/blog/accelerating-generative-ai-2/)
- [S] PyTorch's CUDA-free Llama 3 experiment: a Triton flash-attention kernel was 1.6x slower than CUDA SDPA, and Triton matmuls 1.2-1.4x slower than CUDA. — [PyTorch blog](https://pytorch.org/blog/cuda-free-inference-for-llms/)
- [S] PyTorch reports up to 35% kernel speedup from fusing normalization into attention; the Chronicals paper self-reports 7x forward and 6.2x backward for a fused RMSNorm kernel. — [PyTorch blog](https://pytorch.org/blog/towards-free-normalization-fusing-normalization-into-gemm-and-attention-kernels/); [arXiv 2601.02609](https://arxiv.org/pdf/2601.02609)
- [F] llm.c keeps a `dev/cuda` library of hand-written, documented kernels and reports being about 7% faster than PyTorch Nightly, with no benchmark setup given. — [llm.c README](https://raw.githubusercontent.com/karpathy/llm.c/master/README.md)

### Inferences
- The MoE result is the pessimistic case (many small launches). A dense 3B model at batch 256 spends proportionally more time in large matmuls, where hand-written code will not beat cuBLAS, so the ceiling for norm/activation fusion is likely single-digit percent end to end.
- The most defensible kernel for this project is a fused sampling step (temperature, top-p, multinomial, end-of-sequence bookkeeping), mainly because it removes Python and launch overhead per token. I found no published number for it.
- My effort estimate (unsourced): one fused Triton kernel with tests and a benchmark, 15-30 hours; a correct backward for training use roughly doubles that.
- Measurable output: per-operation latency and percent of peak bandwidth, plus an honest end-to-end tok/s delta.

### Gaps
- No end-to-end measurement of hand-written kernels on a dense small model at batch-of-hundreds.
- No published custom sampling-kernel benchmarks found.

## 4. Own autograd/tensor engines

### Takeaway
The successful solo projects are small, narrowly scoped and educational: micrograd is about 150 lines, llama2.c's inference file about 500-700 lines, llm.c's CPU reference about 1,000 lines. They earned large followings for clarity, not speed; matching PyTorch took llm.c direct use of cuBLAS/cuDNN, and tinygrad grew to about 19,000 lines with a funded team.

### Cited Findings
- [F] micrograd: engine about 100 lines, nn library about 50 lines; scalar-valued reverse-mode autodiff only; educational; tests use PyTorch as the gradient reference. — [micrograd README](https://raw.githubusercontent.com/karpathy/micrograd/master/README.md)
- [F] llama2.c: inference in one C file (README says about 700 lines in one place and about 500 in another); stories15M runs about 110 tok/s on an M1 MacBook Air; Llama 2 7B float32 about 4 tok/s on 96 CPU threads; int8 version 4.6 to 14 tok/s (about 3x) with the checkpoint shrinking 26 GB to 6.7 GB; about 44 listed ports. — [llama2.c README](https://raw.githubusercontent.com/karpathy/llama2.c/master/README.md)
- [F] llm.c: CPU fp32 reference is "~1,000 lines of clean code in one file"; GPU path about 7% faster than PyTorch Nightly (no methodology given); uses cuBLAS/cuBLASLt/cuDNN; 18 listed ports across 16 languages or platforms. — [llm.c README](https://raw.githubusercontent.com/karpathy/llm.c/master/README.md)
- [S] A 2024 Hackaday article reported llm.c's CPU path running 6x slower than PyTorch's CPU implementation at the time. — [Hackaday](https://hackaday.com/2024/04/28/train-a-gpt-2-llm-using-only-pure-c-code)
- [S] tinygrad dropped its original 1,000-line cap; the codebase was 14,556 lines in July 2025 and 18,935 lines excluding tests in December 2025. — [geohot blog](https://geohot.github.io/blog/jekyll/update/2025/12/29/five-years-of-tinygrad)
- [F] nanochat: full pipeline (tokenizer, pretraining, finetuning, eval, inference engine with KV cache, an RL script) in plain PyTorch; 61.3k stars; GPT-2-level training in about 1.65-3 hours on 8xH100 (about $48); a CPU/MPS script trains a much smaller model with the warning "You will not get strong results in this way". — [nanochat](https://github.com/karpathy/nanochat)
- [F] GRPO-Zero itself, a small from-scratch trainer, has about 1.9k stars and 101 forks. — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)

### Inferences
- A custom autograd for ThinkForge would not make training faster or cheaper; the precedent says its value is teaching and portfolio. The narrow version that fits the project is a hand-derived backward pass for the transformer block, verified against torch.autograd, which also enables custom memory tricks (section 5).
- My effort estimate (unsourced): hand-written backward for one Qwen block with gradient checks, 40-80 hours; a general tensor/autograd engine with GPU support, several hundred hours and outside the budget's sensible use.
- Measurable output: max gradient error versus autograd, and peak memory versus the autograd path.

### Gaps
- No source gives development hours for any of these projects.
- Star counts for micrograd, llm.c, llama2.c and tinygrad were not retrieved.

## 5. Memory engineering for training

### Takeaway
The measured levers are gradient checkpointing (QLoRA: 567 MB to 18 MB of input gradients per sequence), 8-bit optimizer state (75% less optimizer memory) and sharing one weight copy between rollout and training (Unsloth: several GB). The correctness issue to check first is bfloat16 master weights: sources agree small AdamW updates can be silently rounded away, which matters for full-weight training but not for LoRA adapters kept in float32.

### Cited Findings
- [F] QLoRA, 7B model, batch size 1: LoRA input gradients take 567 MB, LoRA parameters 26 MB, the 4-bit base 5,048 MB; with gradient checkpointing input gradients average 18 MB per sequence. "Most of the memory footprint for LLM finetuning comes from activation gradients." — [QLoRA paper](https://ar5iv.labs.arxiv.org/html/2305.14314)
- [F] QLoRA's paged optimizers (NVIDIA unified memory) absorb checkpointing memory spikes and matched regular optimizer speed at batch size 16 on 65B models. — [QLoRA paper](https://ar5iv.labs.arxiv.org/html/2305.14314)
- [F] GRPO-Zero's 24 GB config offloads the optimizer to CPU; the author says overhead is small; no number given. — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)
- [S] bitsandbytes 8-bit optimizers: 75% less optimizer-state memory versus 32-bit; the paper says optimizer state is 33-75% of training memory; small tensors (threshold 4,096 elements in some doc versions, 16,384 in an example in others) stay 32-bit. — [bitsandbytes docs](https://huggingface.co/docs/bitsandbytes/en/optimizers); [arXiv 2110.02861](https://arxiv.org/pdf/2110.02861v1)
- [S] bf16 weights cannot absorb updates smaller than roughly 1/128 of the weight's magnitude (7 mantissa bits); a 2026 fine-tuning paper puts the threshold at about 0.2-0.4% and says the loss still falls while updates are erased. — [arXiv 2408.15793](https://arxiv.org/pdf/2408.15793); [arXiv 2610.31859](https://arxiv.org/pdf/2610.31859)
- [S] Standard fix is a float32 master copy and float32 Adam state with bf16 compute; alternatives are stochastic rounding or a correction term, with one academic run reporting pure bf16 39% faster than mixed precision. Sources disagree on whether pure bf16 is safe. — [NVIDIA NeMo docs](https://docs.nvidia.com/nemo/automodel/v0.5/development/mixed-precision-training.md); [adamw_bfloat16](https://github.com/arogozhnikov/adamw_bfloat16/blob/main/README.md); [arXiv 2408.15793](https://arxiv.org/pdf/2408.15793)
- [F] Unsloth shared weights and "standby": Qwen2.5-14B on an H100 at 32,768 sequence length with 8 generations peaked at 43,042 MiB with standby versus 52,084 MiB without; Qwen2.5-3B on an A100 40GB with 8 generations reached about 6K sequence length without standby, 10K+ with, versus about 1K for TRL; training time changed by under 1%. — [Unsloth memory-efficient RL](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl)
- [S] Unsloth claims 90% less VRAM than other GRPO LoRA implementations: Llama 3.1 8B at 20K context, 510.8 GB (TRL + FA2) versus 54.3 GB. Vendor-reported. — [Unsloth GRPO blog](https://unsloth.ai/blog/grpo)

### Inferences
- ThinkForge already has one weight copy for rollout and training, so Unsloth's shared-weight saving is already banked. The remaining lever in the same family is freeing the roughly 10 GB KV cache before the training pass.
- If ThinkForge updates all weights in bf16, a cheap, high-value experiment is to count the fraction of parameters whose value changes per optimizer step. A low fraction would confirm the erased-update problem. Float32 masters for a 3B model cost about 12 GB plus 24 GB of Adam state, which does not fit 24 GB; LoRA (float32 adapters, tens of MB) sidesteps it entirely.
- "Gradient checkpointing" and "activation recomputation" are the same trade (store fewer activations, recompute on backward); the usual cost is roughly one extra forward pass. I found no measured time overhead in a fetched source.
- Sequence-length bucketing for the training pass should cut padded compute by the same mean/max length ratio as section 1's compaction; no published number found.
- My effort estimates (unsourced): hand-written LoRA 10-20 hours; 8-bit Adam state 20-40 hours; update-erasure diagnostic 5-10 hours; length bucketing 5-15 hours.
- Measurable outputs: peak VRAM per phase, seconds per training pass, fraction of weights updated per step.

### Gaps
- No measured time overhead for gradient checkpointing, and no measured slowdown for CPU-offloaded optimizer state.
- No published numbers for sequence-length bucketing in RL fine-tuning.

## 6. Supporting more model families from scratch

### Takeaway
Qwen3, Llama 3.x, SmolLM2 and Phi-4-mini are small deltas from a Qwen2.5 implementation (config values, QK-norm, bias flags, chat template); Gemma 3 is the one substantially different family (extra norms, GELU-gated MLP, 5:1 sliding-window/global attention). Several details I wanted were not confirmed from primary sources and are listed as gaps.

### Cited Findings
- [F] Qwen2.5-3B config: 36 layers, hidden 2048, FFN 11008, 16 heads with 2 KV heads, RoPE theta 1,000,000, vocab 151,936, tied embeddings, SiLU, RMSNorm eps 1e-6, bf16. — [Qwen2.5-3B config](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/config.json)
- [F] Qwen3-1.7B config: 28 layers, hidden 2048, FFN 6144, 16 heads with 8 KV heads, head dim 128, no attention bias, RoPE theta 1,000,000, vocab 151,936, tied embeddings, SiLU, max positions 40,960. — [Qwen3-1.7B config](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json)
- [F] Qwen3 adds QK-norm: RMSNorm applied to queries and keys before RoPE. Dense sizes are 0.6B, 1.7B, 4B, 8B, 14B, 32B. Qwen3 0.6B is deeper and narrower than Llama 3 1B. — [Raschka, Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- [F] Gemma 3: RMSNorm both before and after the attention and feed-forward modules; grouped-query attention with QK-norm; sliding-window attention with window 1024 and a 5:1 local-to-global layer ratio (Gemma 2 used 4096 and 1:1); sliding windows reduce KV memory with minimal perplexity impact in Google's ablation. — [Raschka, Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- [F] Summary table: Llama 3 uses RMSNorm, RoPE, GQA, SwiGLU; Qwen3 the same plus QK-norm; Gemma 3 uses GeGLU instead of SwiGLU. — [Raschka FAQ](https://sebastianraschka.com/faq/docs/gpt-llama-qwen-gemma-comparison.html)
- [F] SmolLM3 (3B) is described as fairly standard, with RoPE apparently omitted in some layers (the article suggests every 4th layer, unconfirmed). — [Raschka, Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- [S] Phi-4-mini (from community copies of the config): Phi3 architecture, 32 layers, hidden 3072, 24 heads with 8 KV heads, vocab 200,064, tied embeddings. — [config copy](https://huggingface.co/evilsocket/Phi-4-mini-instruct/blob/main/config.json)
- [S] SmolLM2 uses the Llama architecture with tied embeddings and a 49,152 vocab; the 135M model has 30 layers, hidden 576, 9 heads with 3 KV heads. — [config copy](https://huggingface.co/joheras/SmolLM/blob/main/config.json)
- [F] Raschka maintains standalone from-scratch Qwen3 notebooks (dense and KV-cache variants), usable as a reference implementation. — [rasbt/qwen3-from-scratch](https://huggingface.co/rasbt/qwen3-from-scratch)

### Inferences
- From Qwen2.5 to Qwen3: add optional per-head RMSNorm on q and k, drop the attention bias, change config numbers, and handle the thinking-mode chat template. My estimate 10-20 hours including a logit-match test.
- Llama 3.2, SmolLM2 and Phi-4-mini are config-driven variants (untied versus tied embeddings, bias flags, RoPE base, tokenizer and template). My estimate 8-15 hours each, mostly tokenizer and template work.
- Gemma 3 needs four norms per block, a GELU-gated MLP, per-layer attention masks for sliding windows, and a KV cache that can truncate to the window on local layers. My estimate 30-50 hours.
- The measurable result per family is a maximum absolute logit difference against the Hugging Face reference on fixed prompts, plus parameter count and tok/s.

### Gaps
- Not confirmed from a primary source: Qwen2.5's q/k/v bias setting, Gemma 3's embedding scaling and RoPE bases per layer type, Llama 3.2's embedding tying, Phi-4-mini's official config, SmolLM3's exact layer pattern.
- Raschka's article was read only to character 100,000 of about 138,770; later sections were not covered.
- No line counts found for from-scratch implementations of these families.

## 7. Running on free/low-end hardware

### Takeaway
GRPO with LoRA on a 4-bit 1-4B model on a free 16 GB T4 is shipped in official tutorials and has one set of measured numbers (Qwen3-4B, about 13-15 GiB, 28 steps in 39 minutes), but with 6-8 generations per prompt rather than 256. Apple Silicon GRPO tooling exists for 0.5B models, with no independent benchmark found.

### Cited Findings
- [F] Unsloth, Qwen3-4B on a T4: about 15.1 GiB without standby at 0.7 memory utilization, 28 steps in 39 minutes; with standby about 13 GiB peak, mostly 10-11 GiB; without standby at 0.8-0.9 utilization it runs out of memory even at batch size 1. — [Unsloth memory-efficient RL](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl)
- [F] Hugging Face course: GRPO on Gemma 3 1B, 4-bit, LoRA rank 32, 6 generations, 1024 max length, 250 steps, "can be run on a free Google Colab T4 GPU"; no accuracy result reported. — [HF LLM course ch. 12.6](https://huggingface.co/learn/llm-course/en/chapter12/6)
- [S] Unsloth's guide cites 5 GB VRAM for GRPO on Qwen2.5-1.5B and a rule of thumb that 4-bit QLoRA needs about as many GB as the model has billions of parameters, rising with context. — [Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide)
- [S] mlx-lm-lora supports GRPO (plus Dr. GRPO and GSPO variants) on Apple Silicon; its README example uses Qwen2.5-0.5B with group size 4. A second project, mlx-guided-grpo, shows a Qwen2.5-0.5B 4-bit example with self-reported comparisons. — [mlx-lm-lora](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora); [mlx-guided-grpo](https://awesome.ecosyste.ms/projects/github.com%2Fadeelahmad%2Fmlx-guided-grpo)
- [S] Batched inference on Apple Silicon: Qwen3-0.6B at 441 tok/s single request and 1,642 tok/s at 16 concurrent. — [arXiv 2601.19139](https://arxiv.org/pdf/2601.19139)
- [F] CPU reference points: llm.c reports roughly 1.3-1.5 s per GPT-2 124M training step on an M3 Max; nanochat's CPU/MPS path defaults to float32 and trains only a much smaller model. — [llm.c README](https://raw.githubusercontent.com/karpathy/llm.c/master/README.md); [nanochat](https://github.com/karpathy/nanochat)
- [F] GRPO-Zero's smallest documented target is a 24 GB GPU with CPU-offloaded optimizer. — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)

### Inferences
- The T4 evidence is 28 steps in 39 minutes (about 84 s/step) with a handful of generations per step; ThinkForge reports a similar step time with 256 rollouts on a much larger GPU. A T4 port means cutting rollouts per step by roughly 10-30x or accumulating over many small sub-batches.
- A T4 (Turing) has no native bfloat16 support in the way Ampere cards do (nanochat falls back to float32 below SM 80), so a T4 port likely needs fp16 autocast or float32 with a smaller model. This should be tested, not assumed.
- A plausible free-tier target: Qwen2.5-0.5B or 1.5B, hand-written LoRA, int8 or int4 base, 16-32 rollouts per sub-batch with gradient accumulation. A working run at this scale would be a distinctive result because the published T4 recipes all depend on Unsloth, vLLM and bitsandbytes.
- Measurable outputs: peak VRAM under 15 GiB, seconds per step, and task accuracy versus the 48 GB configuration at equal total rollouts.

### Gaps
- No published accuracy results for any T4 GRPO run; the tutorials report none.
- No independent benchmark of GRPO training speed on Apple Silicon or CPU.
- No evidence found for a from-scratch (no Unsloth/vLLM) GRPO run on 16 GB.

# Build ThinkForge's foundation tests-first, GPU-last

Build Phase 1 in this order: the safe checker, then the split, solver and statistics code, then seeding and two small changes to `rollout`, then exact resume, the evaluation harness, LoRA, the interruption wrapper, and last the ablation. Almost all of it can be written and verified on a laptop CPU with a two-layer random model, and a GPU is needed for only six short checks before the paid runs. Four findings from reading the code and the PyTorch 2.6 source change how the items should be built. First, `Optimizer.load_state_dict` casts optimizer state to the parameter's dtype and device, so a naive resume would move `MemoryEfficientAdamW`'s CPU float32 state onto the GPU in bfloat16 and the subclass needs its own override. Second, evaluation samples from the same global random stream as training, so the evaluation schedule changes the training run until evaluation gets its own generator. Third, the current 128-row test set shares 15 problems with the training rows and resolves accuracy only to about ±8.5 points. Fourth, three seeds per arm cannot produce a significant seed-level result (the smallest possible exact p-value is 0.10), so the ablation must be planned and worded as a direction-and-mechanism study. One limit applies throughout: the checker, solver, split and statistics code below was run on CPython 3.14.0, but no PyTorch snippet was executed, because PyTorch was not installed on the research machine. Treat every PyTorch snippet as a sketch that the tests in this guide must confirm.

## Five facts about today's code shape every item

The guide refers to the ThinkForge files by name (`train.py`, `thinkForge.py`, `optimizer.py`, `qwen2_model.py`, `countdown_task.py`, `config.yaml`); the upstream equivalents are in [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero). Five behaviours matter for more than one item.

**Sampling uses the global random stream.** `rollout` in `thinkForge.py` calls `torch.multinomial(probs, num_samples=1)` with no `generator` argument, and `evaluate()` in `train.py` calls the same `rollout` every 10 steps. Training and evaluation therefore draw from one global CUDA stream. Changing `eval_interval` or `test_size` changes every later training sample.

**The data-order generator is never seeded.** `train.py` seeds only `torch.random.manual_seed(seed)` and passes an unseeded `torch.Generator(device=device)` to the shuffling `DataLoader`. The question order probably does not depend on `random_seed` at all. That is unverified, so print the first batch under two seeds to check.

**Checkpoints hold weights only.** `train.py` writes `torch.save(model.state_dict(), ...)` every 100 steps directly to the final filename, with no optimizer state, step or random state, and there is no load path ([upstream train.py](https://raw.githubusercontent.com/policy-gradient/GRPO-Zero/main/train.py)).

**The model is never put in eval mode.** `train.py` calls `.train()` once and nothing calls `.eval()`. Any dropout added later would be active during rollouts and evaluation.

**Full fine-tuning updates bfloat16 weights directly.** bfloat16 keeps 8 significant bits, so an update smaller than half the spacing at a weight's magnitude is rounded away. By that arithmetic, at learning rate 1e-5 a weight with magnitude of about 0.004 or more does not move on a single Adam-sized step. One 2026 preprint reports that training bf16 parameters without a float32 master copy "freezes 36-99% of coordinates" ([arXiv 2610.37719](https://arxiv.org/abs/2610.37719)); only its abstract was read. Whether this happens on Qwen2.5-3B is unmeasured. It affects how the LoRA comparison and the ablation are read.

Two changes are shared by items 1, 3 and 6, so make them once and early. Give `rollout` two new parameters, `temperature=1.0` and `generator=None`, with defaults that keep training behaviour identical: use `argmax` when the temperature is 0, otherwise `softmax(logits / temperature)` and `torch.multinomial(..., generator=generator)`. Then split the seed into `data_seed` (question order) and `seed` (everything else), and seed Python, NumPy and torch explicitly.

## Item 1: exact resume hinges on one optimizer override and RNG restored last

### What to save, and when

Save at a step boundary only: after `optimizer.step()`, after any evaluation due at that step, and after logging. Work since the last boundary is redone, and redone identically. The checkpoint needs the following.

| Entry | Why | Notes |
|---|---|---|
| `model.state_dict()` (or the adapter dict in LoRA runs) | weights | KV cache and `inv_freq` are non-persistent buffers and need no saving |
| `optimizer.state_dict()` | Adam moments and step count | see the override below |
| `step` | loop position; keeps evaluation and checkpoint steps aligned | |
| `torch.cuda.get_rng_state_all()` | token sampling; the critical one | a list of tensors |
| `torch.get_rng_state()` | any CPU-side torch randomness | cheap |
| `data_seed`, `epoch` | data order (design below) | no generator state needed |
| config, torch version, GPU name, `memory_efficient_adamw` flag, run directory name | refuse or warn on a mismatched resume; keep one TensorBoard run | plain dict |

Hugging Face Trainer and Accelerate save the same four random states (Python, NumPy, torch CPU, torch CUDA), while nanoGPT saves none and so resumes without being exact ([transformers trainer.py](https://github.com/huggingface/transformers/blob/v4.48.0/src/transformers/trainer.py), [accelerate checkpointing.py](https://github.com/huggingface/accelerate/blob/v1.3.0/src/accelerate/checkpointing.py), [nanoGPT train.py](https://github.com/karpathy/nanoGPT/blob/master/train.py)). ThinkForge's training path does not use Python `random` or NumPy randomness, so those two are optional. Store state tensors, never `torch.Generator` objects: from 2.6, `torch.load` defaults to `weights_only=True`, and `Generator` is not on the allow-list ([serialization notes](https://docs.pytorch.org/docs/2.6/notes/serialization.html), [_weights_only_unpickler.py](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/_weights_only_unpickler.py#L149-L220)).

Restore order matters. Build the model, optimizer and data loader first, then restore random states last, immediately before the loop, so nothing between restore and the first step consumes random numbers. Always load with `map_location="cpu"`; without it a second copy of the weights and optimizer state lands briefly on the GPU.

```python
ckpt = torch.load(path, map_location="cpu", weights_only=True)
model.load_state_dict(ckpt["model"])
optimizer.load_state_dict(ckpt["optimizer"])
start_step = ckpt["step"]
# ... build the data loader from start_step ...
torch.set_rng_state(ckpt["rng"]["torch_cpu"])
torch.cuda.set_rng_state_all(ckpt["rng"]["torch_cuda"])   # last, right before the loop
```

### The MemoryEfficientAdamW trap

In PyTorch 2.6, `load_state_dict` passes every state tensor through `_process_value_according_to_param_policy`, which returns `value.to(dtype=param.dtype, device=param.device)` for everything except `step` ([optimizer.py lines 737-765](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/optimizer.py#L737-L765)). `load_state_dict` calls that method on the base class by name, so overriding the static method in a subclass has no effect ([lines 893-934](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/optimizer.py#L893-L934)). `AdamW.__setstate__` then turns a non-tensor `step` into a tensor ([adamw.py lines 109-130](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/adamw.py#L109-L130)).

With `memory_efficient_adamw: false` (today's config) this is harmless: state already has the parameter's dtype and device. With it enabled, the optimizer keeps `exp_avg` and `exp_avg_sq` on the CPU in float32 and `step` as a Python int. A naive load would do three things, all inferred from the source and not reproduced: downcast the moments to bfloat16 (ending exactness), allocate about 12 GB of extra GPU memory (silently disabling the offload), and change the bias-correction arithmetic from Python floats to a float32 tensor. The fix is an override that lets the base class restore only hyperparameters and then attaches state by hand.

```python
def load_state_dict(self, state_dict):
    if not self.enabled:
        return super().load_state_dict(state_dict)
    super().load_state_dict({"state": {}, "param_groups": state_dict["param_groups"]})
    params = [p for g in self.param_groups for p in g["params"]]
    for idx, saved in state_dict["state"].items():
        new = {"step": int(saved["step"])}                      # keep a Python int
        for k in ("exp_avg", "exp_avg_sq"):
            t = saved[k].to(device="cpu", dtype=torch.float32)
            new[k] = t.pin_memory() if self.pin_memory else t   # pinning is not saved
        self.state[params[idx]] = new
```

This relies on `state_dict()` numbering parameters in order across groups, which matches the positional pairing in the base class ([lines 867-891](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/optimizer.py#L867-L891)). No `state_dict()` override is needed for saving. Record the `enabled` flag in the checkpoint and refuse to resume if it differs.

### Data order without generator state

`RandomSampler` draws the whole permutation when iteration starts, and creating any `DataLoader` iterator draws one extra number from the loader's generator ([sampler.py](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/utils/data/sampler.py#L176-L201), [dataloader.py](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/utils/data/dataloader.py#L672-L676)). Saving generator state mid-epoch therefore captures the wrong moment. The simplest correct design derives the permutation from the seed and treats the step as the position.

```python
cpu_gen = torch.Generator(device="cpu").manual_seed(data_seed + epoch)
perm = torch.randperm(len(train_dataset), generator=cpu_gen, device="cpu").tolist()
remaining = perm[start_step * NUM_QUESTIONS_PER_BATCH:]
loader = DataLoader(Subset(train_dataset, remaining), shuffle=False,
                    batch_size=NUM_QUESTIONS_PER_BATCH,
                    collate_fn=CountdownTasksDataset.collate_fn,
                    generator=torch.Generator(device=device))  # keeps the base-seed draw off the global RNG
```

Two pitfalls follow. Under `torch.set_default_device("cuda")`, `randperm` needs the explicit `device="cpu"` or it will reject the CPU generator (inferred, untested). And every `DataLoader` must get a dedicated generator: with `generator=None` under a CUDA default device, the base-seed draw comes from the global CUDA stream and shifts rollout sampling. This design changes the data order relative to runs made with the current code, which is acceptable because no earlier run needs reproducing.

### Atomic writes and size

Write to a temporary file in the same directory, flush, `fsync`, then `os.replace` onto the final name, so a kill mid-write never destroys the previous good checkpoint. The atomicity of `os.replace` is the documented POSIX behaviour as recalled; the [os.replace docs](https://docs.python.org/3/library/os.html#os.replace) were not re-read.

```python
def save_checkpoint_atomic(obj, path):
    path = Path(path); tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)                        # same directory, so same filesystem
    fd = os.open(path.parent, os.O_RDONLY)       # persist the rename (POSIX only)
    try: os.fsync(fd)
    finally: os.close(fd)
```

Sizes follow from the model's dimensions in `qwen2_model.py` (hidden 2048, 36 layers, tied embeddings), which give 3,085,938,688 parameters. Weights in bfloat16 are about 6.2 GB. A full resumable checkpoint is about 18.5 GB with stock AdamW and about 31 GB with the float32 CPU state. Keep one `latest.pt` (plus a `previous.pt` slot) with full state, and weights-only milestones at long intervals. Loading needs the whole file in host RAM, so saving model and optimizer as two files halves the peak.

### Determinism limits

PyTorch states that "completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms" ([reproducibility notes](https://docs.pytorch.org/docs/2.6/notes/randomness.html)). Bit-exact resume is a realistic goal only on the same GPU model, driver and build. Because rollouts sample tokens, a one-bit logit difference eventually flips a token and the runs diverge completely, so the test is exact equality, not a tolerance. For a GPU verification run, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before Python starts, then `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark = False` and `cudnn.deterministic = True` ([use_deterministic_algorithms](https://docs.pytorch.org/docs/2.6/generated/torch.use_deterministic_algorithms.html)).

The open risk is `scaled_dot_product_attention`, which the model calls directly. The 2.6 docs say it "may select a nondeterministic algorithm to increase performance" and that its output "may be different depending on what backend kernel is chosen" ([SDPA docs](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.scaled_dot_product_attention.html)). No primary source settles whether the 2.6 kernels are run-to-run deterministic. Settle it empirically: run the same update twice from the same state on the target GPU and compare gradients bit for bit, or force the math backend with `torch.nn.attention.sdpa_kernel` for the verification run. A resume on a different GPU model is correct but not bit-identical; compare only the first step loosely, and after that compare curves statistically.

### The resume test

Use three separate processes on CPU with a tiny random model of the same `Transformer` class (two layers, hidden size 64, float32). Process A runs 2N steps. Process B runs N steps, saves, and exits. Process C starts a new interpreter, loads, and runs N more. Separate processes matter because an in-process resume can pass while relying on state that was never saved. A and C must match exactly on, strongest signal first: sampled token ids per step, batch identity per step, loss and grad norm as exact floats (`float.hex()`), and a SHA-256 over every model and optimizer tensor.

Give the test power with negative controls, each of which must make it fail: skip the RNG restore, skip the optimizer restore, resume with the step off by one. Put an evaluation call inside the tested window. Run it for both optimizer settings (`false`, and `true` with `pin_memory=False`), which exercises the override. The CPU test needs `torch.cuda.synchronize()` in `train.py` guarded behind `device.type == "cuda"` and the same `torch.set_num_threads` in all three processes. A CPU pass validates the save and restore logic only; repeat the same test on the rented GPU for evidence of bit-exact GPU resume.

## Item 2: an AST walker over exact fractions replaces eval

### Design

The current checker runs `eval` behind the character allowlist `[0-9+\-*/() ]`. Behind that allowlist no name, attribute or string can be written, so the realistic risk is a hang or silent mis-scoring, not code execution; that conclusion is reasoning from the regex, not a cited security analysis. Probing on CPython 3.14.0 found four real defects. `eval("9**9**9")` did not finish in 10 seconds, and upstream has no guard (ThinkForge's fork rejects `**` and `//` by string test). A digit run longer than 4,300 characters raises an uncaught `ValueError`, because the `int()` conversion sits outside the `try`. The checker accepts strings the rules do not intend: unary signs (`-3+5`), `00`, and one trailing newline, because `re.match` with `$` matches before a final newline. And a bare `except` hides all of it.

`ast.literal_eval` cannot do the job; the docs say it "is not capable of evaluating arbitrarily complex expressions, for example involving operators" ([ast docs](https://docs.python.org/3/library/ast.html)). The recommended design is: cap the length, apply the allowlist with `fullmatch`, parse with `ast.parse(text, mode="eval")`, then walk the tree with a node allowlist and compute with `fractions.Fraction`. Parsing does not evaluate, so the power tower costs nothing once the walker refuses `ast.Pow`. Return a reason code with every verdict and store it in `reward_info`; it gives the harness a failure taxonomy for free.

```python
import ast, re
from collections import Counter
from fractions import Fraction

MAX_EXPR_CHARS, MAX_NODES, MAX_LITERAL_DIGITS = 100, 40, 4
_ALLOWED = re.compile(r"[0-9+\-*/() ]+")              # always fullmatch
_LEADING_ZERO = re.compile(r"(?<![0-9])0[0-9]")
_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
           ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}

class Rejected(Exception): pass

def parse_expression(text, allow_unary=False):
    if not isinstance(text, str): raise Rejected("not_str")
    text = text.strip(" ")
    if not text: raise Rejected("empty")
    if len(text) > MAX_EXPR_CHARS: raise Rejected("too_long")
    if not _ALLOWED.fullmatch(text): raise Rejected("bad_char")
    if _LEADING_ZERO.search(text): raise Rejected("leading_zero")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise Rejected("syntax") from None
    literals, n_nodes = [], 0
    def ev(node):
        nonlocal n_nodes
        n_nodes += 1
        if n_nodes > MAX_NODES: raise Rejected("too_many_nodes")
        if isinstance(node, ast.Constant):
            v = node.value
            if type(v) is not int: raise Rejected("non_int_literal")   # bool is an int subclass
            if v >= 10 ** MAX_LITERAL_DIGITS: raise Rejected("literal_too_big")
            literals.append(v); return Fraction(v)
        if isinstance(node, ast.BinOp):
            fn = _BINOPS.get(type(node.op))
            if fn is None: raise Rejected("bad_operator")              # Pow, FloorDiv, Mod
            left, right = ev(node.left), ev(node.right)
            try: return fn(left, right)
            except ZeroDivisionError: raise Rejected("div_by_zero") from None
        if allow_unary and isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub): return -ev(node.operand)
            if isinstance(node.op, ast.UAdd): return ev(node.operand)
        raise Rejected("bad_node:" + type(node).__name__)              # Call, Tuple, UnaryOp
    return ev(tree.body), literals

def check_expression(text, numbers, target, allow_unary=False):
    try: value, literals = parse_expression(text, allow_unary)
    except Rejected as e: return False, str(e)
    if Counter(literals) != Counter(int(n) for n in numbers): return False, "wrong_numbers"
    if value != Fraction(int(target)): return False, "wrong_value"
    return True, "ok"
```

### Pitfalls

The length cap must come before `ast.parse`: the docs warn that "it is possible to crash the Python interpreter with a sufficiently large/complex string" ([ast docs](https://docs.python.org/3/library/ast.html)). Strip spaces before parsing, because `ast.parse(" 1+2", mode="eval")` raises `IndentationError` while the prompt's own example is `<answer> (1 + 2) / 3 </answer>`. Use `ast.Constant` only; `ast.Num` was removed in Python 3.14, and many older snippets use it. Keep `[0-9]` in the regex, since `\d` in a `str` pattern also matches non-ASCII digits. Compare multisets with `Counter`, because 23,003 of the dataset's 490,364 rows repeat a number ([Countdown-Tasks-3to4](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)). All probes were run on 3.14.0 only; error types differ across versions, so re-run them on the interpreter the repo pins.

Keep the rule "every number exactly once" and keep rejecting an `= target` suffix. TinyZero, nano-aha-moment and GRPO-Zero all enforce both, with a 1e-5 tolerance ([TinyZero countdown.py](https://raw.githubusercontent.com/Jiayi-Pan/TinyZero/main/verl/utils/reward_score/countdown.py), [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py)). Exact fractions agree with that tolerance on this dataset's ranges and stay right if the ranges change. Three policy choices change accuracy slightly and must be written down: unary sign (strict default: reject), `00` (reject), and whitespace other than spaces (reject). Rejecting unary signs departs from every eval-based checker, so keep `allow_unary` as a flag and report how often it matters on real model output. The prompt says each number "can only be used once" while the checker demands all numbers; leave the prompt alone for comparability and state the rule in the README.

### Verification

Use three layers of tests, all CPU and standard library. The first is a fixed table; the reference checker passed all 45 cases tried. A selection follows, with the cases where the old checker differs marked.

| Input | Numbers, target | Verdict | Reason | Old checker |
|---|---|---|---|---|
| `(1 + 2) * 3` | [1,2,3], 9 | accept | ok | accept |
| `7/2*4` | [7,2,4], 14 | accept | ok | accept |
| `1+2` | [1,2,3], 3 | reject | wrong_numbers | reject |
| `2**3` | [2,3], 8 | reject | bad_operator | reject |
| `-3+5` | [3,5], 2 | reject | bad_node:UnaryOp | **accept** |
| `00+3+5` | [0,3,5], 8 | reject | leading_zero | **accept** |
| `3+5\n` | [3,5], 8 | reject | bad_char | **accept** |
| `3+5=8` | [3,5], 8 | reject | bad_char | reject |
| `(3)(5)` | [3,5], 15 | reject | bad_node:Call | reject |
| `5/(3-3)` | any | reject | div_by_zero | reject |
| fullwidth `３+5` | [3,5], 8 | reject | bad_char | reject |
| 60 nested parentheses | [3,5], 8 | reject | too_long | **accept** |

The second layer is an agreement run against a frozen copy of the old checker, pasted into the test file so it survives the refactor. On 300,000 seeded random strings the two agreed on 299,250. All 750 disagreements were old-accept, new-reject, and all came from unary signs (636) or a trailing newline (114). The test should assert that the set of disagreement reasons stays inside those two and that the new checker never accepts what the old one rejects. The third layer is a property test against the brute-force solver in item 3: for 3,000 random legal expressions the checker's value was always in the solver's reachable set. Add parser-failure tests (201 nested parentheses, a 200,000-term chain, a null byte) that must return a reason and never raise, and one end-to-end test of `reward_function` with two `<answer>` blocks to pin the extraction rule. The synthetic 0.25% disagreement rate says nothing about real model output; once rollouts are logged, run both checkers over them and report the count per reason.

## Item 3: the 128-row test set leaks 15 problems and resolves only ±8.5 points

### De-duplication and a leakage-free split

The dataset has 490,364 rows and no exact duplicates, but 40,794 rows repeat another row's problem under a permutation of the numbers. The current positional split (test is the last 128 rows) leaks: 15 of the 128 test rows share sorted numbers and target with a training row, and 48 share their number multiset. TinyZero's positional split leaks the same way, with 107 of its 1,024 test rows ([TinyZero preprocess](https://raw.githubusercontent.com/Jiayi-Pan/TinyZero/main/examples/data_preprocess/countdown.py)). All of these counts were measured on the dataset's parquet file.

Split by a stable hash of a canonical key. Hash the sorted number multiset alone, which makes train and test disjoint even for the same numbers with a different target; 358,636 distinct multisets make this free. Open [GRPO-Zero PR #14](https://github.com/policy-gradient/GRPO-Zero/pull/14) keys on multiset plus target with a seeded shuffle, 1,000 test and 500 validation keys; credit it, and say which key ThinkForge uses. Take the N keys with the smallest hash as test and a further set as validation, keep one row per key in both (the smallest row index), and drop every training row whose key is in either. Do not use Python's built-in `hash()`, which is randomised per process. Commit a manifest holding the salt, sizes, row indices and the dataset file's SHA-256.

```python
import hashlib
def canonical_key(nums):
    return ",".join(str(n) for n in sorted(int(x) for x in nums))
def stable_hash(key, salt="thinkforge-countdown-v1"):
    return int.from_bytes(hashlib.sha256(f"{salt}|{key}".encode()).digest()[:8], "big")
```

### Test-set size and intervals

Use 2,000 test problems, with 1,000 as the minimum. At 128 problems and 60% accuracy the Wilson 95% interval is 51.5 to 68.2, about ±8.5 points; at 1,000 it is about ±3.1 and at 2,000 about ±2.2. Two thousand also leaves roughly 1,000 problems per number count for the strata below. Use the Wilson interval by default; it behaves well near 0%, which matters for the base model.

```python
import math
def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
```

Evaluating 2,000 problems every 10 steps costs too much. Keep a monitoring subset of 128 to 256 problems drawn from the validation keys for in-loop curves, and run the full test set only on saved checkpoints. Pick checkpoints on validation and report on test: the maximum of 50 noisy in-loop points on 128 problems can sit several points above the true value.

### Decoding

Make the headline number greedy pass@1. It has no sampling noise, so two checkpoints differ only through their weights and paired tests are clean. Report two secondary numbers: sampled pass@1 at temperature 1 averaged over at least three decoding seeds (the distribution GRPO optimises and what upstream's numbers measured), and pass@k for k of 4 or 8. Evaluation gets its own `torch.Generator`, re-seeded to a fixed value at the start of every evaluation, so the same checkpoint always gets the same sampled score and training is unaffected. "A Sober Look" measured temperature moving accuracy by up to about 15 points on its benchmarks and recommends fixing decoding settings and releasing outputs ([arXiv 2504.07086](https://arxiv.org/html/2504.07086v2)).

Three pitfalls need decisions before any run. Today a truncated response with one complete answer block counts as correct, because `evaluate` ignores `is_finished`. Compute two definitions from the same generations: strict (finished with the end token, full format reward, checker passes) and lenient (checker passes on the first answer block, as upstream does). This guide recommends strict as the headline, since it is what the training reward fully credits, with lenient beside it for comparison with upstream numbers. Second, evaluation currently allows 2,048 tokens against 1,024 in training; pick one limit, state it, and report the fraction of generations that hit it. Third, greedy decoding of bfloat16 logits can still differ across GPUs or batch sizes on near-ties, so record hardware, dtype and batch size.

Save every generation to a JSONL file per checkpoint: problem key, text, token count, finished flag and reason code. All later statistics, re-scoring and paired tests then need no GPU.

### Stratified reporting with a brute-force solver

A single accuracy number hides structure. On a 3,000-row sample, 53% of problems were solvable with addition and subtraction alone and 28% could not be solved without division; all were solvable using every number once. Report accuracy with Wilson intervals for: all problems, three numbers, four numbers, add/subtract only, needs multiplication or division, and needs division. The last stratum is the one most likely to expose a model that learned only add/subtract search. A memoised solver over exact fractions annotates the test set in about a minute of pure Python (26 to 36 ms per problem measured).

```python
from fractions import Fraction
from functools import lru_cache

@lru_cache(maxsize=None)
def _reach(vals, ops):
    """vals: sorted tuple of Fractions. Values reachable using every element exactly once."""
    if len(vals) == 1: return frozenset(vals)
    out = set()
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            a, b = vals[i], vals[j]
            rest = vals[:i] + vals[i + 1:j] + vals[j + 1:]
            cands = set()
            if "+" in ops: cands.add(a + b)
            if "*" in ops: cands.add(a * b)
            if "-" in ops: cands.update((a - b, b - a))
            if "/" in ops:
                if b != 0: cands.add(a / b)
                if a != 0: cands.add(b / a)
            for c in cands:
                out |= _reach(tuple(sorted(rest + (c,))), ops)
    return frozenset(out)

def reachable(nums, ops="+-*/"):
    return _reach(tuple(sorted(Fraction(int(n)) for n in nums)), ops)
```

A problem "needs division" when the target is in `reachable(nums)` but not in `reachable(nums, "+-*")`. The solver doubles as a data check: assert every test problem is solvable before spending GPU time.

### Multi-seed statistics

Three sources of noise need separate treatment. Test-set sampling is covered by the Wilson interval. Decoding randomness is covered by greedy decoding or several decoding seeds. Training-seed variance needs several training runs, with every seed's number shown. For one configuration, report each seed's accuracy with its interval, then the mean, minimum, maximum and the number of seeds; if a standard deviation is given, use `ddof=1` and say n. To compare two checkpoints on the same problems, use an exact McNemar test or a paired bootstrap over problems. On synthetic paired data with 1,000 problems, pairing detected a 4.6-point gap (p = 0.0003) that an unpaired comparison, with a detectable difference of about 6.3 points, would likely miss.

```python
import math
def mcnemar_exact(b, c):
    """b: A right, B wrong; c: A wrong, B right. Two-sided exact p-value."""
    n = b + c
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
```

These tests say which checkpoint is better, not which method is better; the method question has the seed as its unit (item 6). For sampled decoding, average each problem's correctness over decoding seeds first and then bootstrap over problems.

### Base-model baseline

Evaluate the untrained model as step 0 of the same pipeline: same chat template, same system and user text, same prefilled "Let me solve this step by step.\n<think>", same decoding, token limit, checker and manifest. Implement it as a `--checkpoint none` path in the evaluation script, not a separate script, so the two can never drift apart. No published zero-shot Countdown number for Qwen2.5-3B-Instruct was found, so this measurement is new. For the baseline and every checkpoint report strict and lenient accuracy, the fraction with full format, with any answer block, finished, and truncated, the mean generated tokens, and the reason-code histogram. A base model that fails through `bad_char` or missing tags tells a different story from one that fails through `wrong_value`. One diagnostic variant is worth running under a clear label: the base model without the prefill, scored leniently. If it scores much higher, part of what training learns is the output format.

### Verification without a GPU

Unit-test the split (three key sets pairwise disjoint, no repeated key in test), the solver (against the checker), and the statistics (Clopper-Pearson for 5 of 10 is 0.1871 to 0.8129; McNemar for b = 10, c = 2 is 0.03857). Then feed the evaluation code a fake `rollout` that returns scripted responses (a perfect answer, a wrong value, a missing tag, a truncated response) and assert that the metrics and JSONL come out as expected. Only the generation step needs the GPU.

## Item 4: float32 adapters on seven linears add 1.87M parameters per rank

### Layers, rank, alpha and learning rate

Use plain LoRA: output `W0 x + (alpha/r) * B(A x)`, with A random, B zero, and the base frozen ([LoRA paper](https://ar5iv.labs.arxiv.org/html/2106.09685)). Adapt all seven `nn.Linear` layers in every block: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`. "LoRA Without Regret" found attention-only adapters weakest and reports that in RL, LoRA "fully matches the learning performance of FullFT" even at rank 1 ([Thinking Machines](https://thinkingmachines.ai/blog/lora/)). Leave the token embedding (which is also the output head), the RMSNorm weights and the q/k/v biases frozen and unadapted. Skip rsLoRA, DoRA and LoRA+ for this phase.

From the model's dimensions, each block's seven layers add 51,968 parameters per unit of rank, so the model adds **1,870,848 × r** trainable parameters: 0.06% of the model at rank 1 and 0.97% at rank 16.

Start at rank 16, alpha 32, dropout 0, weight decay 0. Dropout must be 0 here because the model never enters eval mode and because gradient checkpointing reruns each block during the backward pass. The learning rate cannot be copied from any source. The Thinking Machines post says the best LoRA rate is about 10 times the full fine-tuning rate, which gives 1e-4 from the repo's 1e-5. Other published GRPO settings sit far lower: 1e-5 at rank 1 and alpha 32 in the TRL reproduction, and 1e-6 at rank 32 and alpha 128 in Tina ([TRL](https://huggingface.co/docs/trl/main/en/lora_without_regret), [Tina](https://arxiv.org/html/2504.15777v1)). The effective step on the weight update scales with learning rate times alpha/r, so a rate means nothing without its alpha and rank. Two small-budget papers also report LoRA with GRPO failing to improve, one with rank-8 adapters and one with adapters on query and value in the last third of layers only ([arXiv 2601.06677](https://arxiv.org/html/2601.06677), [arXiv 2504.20834](https://arxiv.org/html/2504.20834)). Sweep {1e-5, 3e-5, 1e-4} on a short budget, then add rank 1 and rank 32 arms at the best rate. One untested risk: ThinkForge updates on 256 episodes per step, well above the TRL page's advice of an effective batch under 32, a finding that was measured in supervised fine-tuning.

### Float32 adapters on a bfloat16 base

Keep A and B as float32 parameters and leave the base in bfloat16. `linear` is on autocast's list of operations that run in the lower precision, so under `torch.autocast(dtype=bfloat16)` the adapter computes in bfloat16 on cast copies while the stored weights, gradients and AdamW state stay float32 ([AMP docs](https://docs.pytorch.org/docs/2.6/amp.html)). That is the standard "float32 master weights" arrangement, and it avoids the rounding problem described earlier: B starts at exactly zero, where any update registers. The handling of mixed dtypes is inferred from the op list and must be confirmed by the dtype test below. Outside autocast a bfloat16 activation meeting a float32 weight raises an error, so tests either run all-float32 or wrap calls in CPU autocast. Never call `model.bfloat16()` after injection; it would silently convert the adapters.

### Implementation

Use a wrapper module swapped in with `setattr`. It computes `B(Ax)` on activations and never builds a full-size matrix, unlike `torch.nn.utils.parametrize`, which rebuilds the full weight on every access. Inject after `Transformer.from_pretrained(...)`: that function builds the model on the meta device and loads with `strict=True`, so injecting first would fail on both counts.

```python
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.scaling = base, r, alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return out + self.scaling * delta.to(out.dtype)

def inject_lora(model, r, alpha, targets=LORA_TARGETS):
    for p in model.parameters(): p.requires_grad_(False)       # freeze first
    for block in model.layers:
        for parent in (block.self_attn, block.mlp):
            for name in targets:
                if hasattr(parent, name):
                    setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha))

def lora_parameters(model):
    return [p for n, p in model.named_parameters() if "lora_" in n]

def lora_state_dict(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
```

The initialisation matches loralib and PEFT ([loralib layers.py](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py), [PEFT layer.py](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py)). Pass `lora_parameters(model)` to both the optimizer and `clip_grad_norm_`, so the logged gradient norm is unambiguous. The clip threshold of 1.0 was chosen for full fine-tuning norms, so log the pre-clip norm and check whether clipping fires on every step.

**Gradient checkpointing.** The repo already calls `checkpoint_sequential(..., use_reentrant=False)`. The docs state that only the reentrant variant needs an input with `requires_grad=True`: "the non-reentrant version does not have this requirement" ([checkpoint docs](https://docs.pytorch.org/docs/2.6/checkpoint.html)). Frozen embeddings are therefore fine, and the PEFT-style workaround of forcing the embedding output to require grad should not be added. Confirm that block 0's adapters receive gradient with the test below.

**Saving.** Save only keys containing `lora_`, and save r, alpha, the target list and the base model name next to the tensors, since the tensors do not record alpha. An adapter file is about 7.5 MB at rank 1 and 120 MB at rank 16, against 6.2 GB for full weights. A full resume state in the LoRA arm (adapters plus two Adam buffers, 12 bytes per parameter) is about 360 MB at rank 16, which makes very frequent checkpoints practical. Load with `load_state_dict(sd, strict=False)` and assert there are no unexpected keys and no missing `lora_` keys.

**Merging.** Keep adapters unmerged throughout training, rollouts included. The policy that samples is then exactly the policy being differentiated, which matters because ThinkForge's loss has no importance ratio to absorb a mismatch. Do not copy loralib's merge-on-eval behaviour: merging into bfloat16 quantises the delta to the weight's spacing (about 1.2e-4 near a weight of 0.02), and merge-then-unmerge does not restore the original. Merge only for export, in float32: `(base.weight.float() + (lora_B @ lora_A) * scaling)`, with no transpose needed. If a bfloat16 merged model is wanted, evaluate it separately, because it is a slightly different policy. Unmerged generation adds 504 small matrix products per token; the cost in FLOPs is about 1 to 2%, but the wall-clock cost in a one-token-at-a-time loop is unmeasured, so time it.

### Tests on CPU

Run these with pytest on a two-layer random model in float32 (hidden 64, intermediate 128, 4 heads, 2 KV heads, vocabulary 100). Tests must not import `train.py`, which sets the default device.

| Test | Assertion | Detail that makes it meaningful |
|---|---|---|
| Identity at init | logits after injection `torch.equal` logits before | B is zero, so equality is exact |
| Only adapters train | every `lora_` parameter has a gradient; every other parameter has `requires_grad False` and no gradient | at init A's gradient is exactly zero, so assert non-zero on `lora_B` only, including block 0 |
| Merged equals unmerged | logits match within 1e-5 after copying the merged weight into the base | randomise B first or the test passes trivially |
| Save/load round trip | a fresh model with loaded adapters gives equal logits; the file holds only `lora_` keys | randomise B first |
| Parameter count | trainable count equals r × per-block sum × layers; the real config gives 1,870,848 × r | pure arithmetic for the real config |
| Generation path | last-token logits from `inference` with the KV cache match `forward`, before and after injection | catches a wrapper that breaks the cached path |
| Dtypes | bfloat16 base under CPU autocast: logits bfloat16, `lora_A` and its gradient float32, base weights bit-identical after one step | loose tolerances |
| One optimizer step | B changed, A unchanged on the first step, every base tensor identical | |

### A fair comparison with full fine-tuning

Tune the learning rate separately per arm on the same short budget (full fine-tuning {3e-6, 1e-5, 3e-5}; LoRA {1e-5, 3e-5, 1e-4}), pick by validation success, and report the sweep. Then hold everything else fixed: base checkpoint, seeds and question order, 32 questions × 8 answers, generation length, clip threshold, steps, and evaluation. Report accuracy at matched steps, peak GPU memory per phase (`torch.cuda.reset_peak_memory_stats()` before rollout and before update), seconds per step split into rollout and update, checkpoint size, trainable parameter count and the pre-clip gradient norm.

Set expectations from arithmetic. Against stock AdamW in bfloat16, LoRA removes about 18.5 GB of gradients and optimizer state from the GPU. It does not reduce activation memory or rollout memory, so the measured peak ratio will be smaller than that. Rollouts will be somewhat slower and updates somewhat faster. Record whether the full arm ran with `memory_efficient_adamw` on, since that changes both its memory and its time.

State the precision confound plainly. The full arm updates bfloat16 weights directly while the LoRA arm updates float32 adapters, so a LoRA win could partly be a precision win. Label the baseline "GRPO-Zero default, bfloat16 weights" and log how many base weights actually changed after N steps in the full arm. A float32-master full arm needs about 49 GB for weights, gradients and optimizer state, which does not fit a 48 GB card without the CPU offload. With no published LoRA-versus-full result on this task, there is no expected effect size to plan seeds against.

## Item 5: plan for zero warning and checkpoint every few steps

### What the providers do

AWS documents a notice "issued two minutes before Amazon EC2 stops or terminates your Spot Instance", says notices are best effort, and recommends checking every 5 seconds ([AWS Spot interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)). The check is an IMDSv2 token request followed by a GET to `http://169.254.169.254/latest/meta-data/spot/instance-action`; it returns 404 when nothing is pending and JSON such as `{"action": "terminate", "time": "..."}` when it is.

RunPod is less certain. No official RunPod documentation was found that states a notice period or signal sequence for interruptible pods. A [RunPod blog post](https://www.runpod.io/blog/spot-vs-on-demand-instances-runpod) is reported to say spot pods can be interrupted without notice, and a community thread gives SIGTERM followed by SIGKILL after 5 seconds; both were seen only as search summaries. What is documented is storage: the container disk is "erased when Pod stops", the volume disk is "retained until Pod deleted", and a network volume is "permanent; portable between Pods" at $0.07 per GB per month ([RunPod pricing](https://docs.runpod.io/pods/pricing)). If the balance reaches zero, pods without a network volume are terminated and their data cannot be recovered. Whether network volumes attach to Community Cloud pods, and whether an interrupted pod restarts and re-runs its start command, were not established; test both on a cheap pod before relying on them.

### Design

A ThinkForge step is a 256-trajectory rollout plus an update, likely a minute or more, and a full checkpoint is 18.5 GB. Neither a 5-second window nor a 2-minute one reliably fits "finish the step, write, upload". Periodic checkpoints are therefore the real protection, and the signal handler is a best-effort extra. Choose the interval by acceptable lost work: today's `ckpt_save_interval: 100` can lose 100 steps, and a full-state `latest.pt` every 5 to 20 steps fits spot usage better. In LoRA runs the state is a few hundred megabytes and can be written every step or two.

The pattern has five parts. Write `latest.pt` atomically to a persistent mount, never the container disk. Copy milestones to object storage in a background process so an upload never blocks training; one 18.5 GB checkpoint costs about $0.34 a month on Cloudflare R2 and $0.13 on Backblaze B2 at list prices ([R2 pricing](https://developers.cloudflare.com/r2/pricing/), [B2 pricing](https://www.backblaze.com/cloud-storage/pricing)). Install a SIGTERM handler that only sets a flag; the loop checks it at the step boundary, saves if the newest checkpoint is stale, and exits. On AWS, add a background thread that polls the metadata endpoint and sets the same flag. Make the entry point auto-resume: if `latest.pt` exists, load it; otherwise start fresh.

```python
stop_requested = False
def _on_sigterm(signum, frame):
    global stop_requested
    stop_requested = True
signal.signal(signal.SIGTERM, _on_sigterm)
# in the loop, after the step's normal checkpoint logic:
if stop_requested:
    save_checkpoint_atomic(state, latest_path)
    sys.exit(0)
```

A shell wrapper restarts the job: `until python train.py --config config.yaml --resume auto; do sleep 10; done`, with a retry limit so a deterministic crash does not loop forever.

### Pitfalls and verification

Never call `torch.save` inside the handler: the signal can arrive in the middle of a CUDA call or of another save. Python runs handlers between bytecodes on the main thread, so a signal that arrives during a long CUDA call is handled only when the call returns, and with a short grace period the process dies first. On resume, log saved against current torch version, GPU name and config hash, and warn on a mismatch, because a restart on different hardware is correct but not bit-identical. Reuse the original run directory, or each restart becomes a separate TensorBoard run.

Verify on CPU with the tiny model. Start a run, send SIGTERM mid-step, and assert a clean exit and a loadable checkpoint. Send SIGKILL during a save (slow the save artificially) and assert that `latest.pt` is still the previous good file. Run the restart wrapper through two forced kills and assert that the final state hash equals an uninterrupted run's; this is item 1's test driven by signals. Test the AWS poller against a local stub server that returns 404 and then 200. On the GPU, one deliberate stop of a cheap interruptible pod answers the open RunPod questions.

## Item 6: three seeds show direction, never significance

### What is being tested

The literature on dividing the advantage by the group standard deviation is split and thin. Dr. GRPO argues the division over-weights too-easy and too-hard questions and removes it, with three seeds and no number for the std effect alone ([Dr. GRPO](https://arxiv.org/html/2503.20783v2)). GDPO found that removing it on a correctness-plus-format reward gave **0% correct format against 76.33%** on a 1.5B model, averaged over five runs ([GDPO](https://arxiv.org/html/2601.05242v1)). A theory paper argues the division is a useful adaptive step size ([arXiv 2601.23135](https://arxiv.org/abs/2601.23135), abstract only). The one small-scale study found, a 1B GSM8K paper with two seeds and 80 steps, has no isolated no-std arm in its text and calls its variants within seed noise ([arXiv 2610.04928](https://arxiv.org/html/2610.04928v1)). No paper found measures this on Countdown with Qwen2.5-3B in a GRPO-Zero-style trainer, so the experiment is not a replication of an existing number.

In ThinkForge the mechanism is specific. The loss already has no per-response length factor, so the no-std arm is effectively the Dr. GRPO estimator. Groups whose rewards are all equal get exactly zero advantage in both arms. The real difference is weighting: the reward is 0.1 × format plus a 0-or-1 answer reward, and with the division a group that differs only in format produces advantages as large as a group that differs in correctness. Worked from the reward levels: in a group with seven answers at 0.10 and one at 0.06, the advantages are +0.375 and −2.63 with the division, and +0.005 and −0.035 without. A lone correct answer among eight gets +2.65 with and +0.875 without. Format-only signals are thus roughly 25 to 175 times smaller than correctness signals in the no-std arm. This predicts slower format learning without the division, in line with GDPO's result on a different task.

### Arms, seeding and equal compute

Run two arms: **A `std`**, the unchanged code, and **B `center`**, reward minus group mean, at the same learning rate and clipping. Every paper found keeps the learning rate fixed and simply deletes the division, so this is the comparison that matches the literature. Do not tune the rate for one arm only. If budget allows, add **C `center_batch`**: centred advantages divided by one batch-level RMS over non-silent episodes, which matches arm A's overall scale and isolates per-group reweighting. This arm is this guide's design, not an established protocol. A "drop zero-variance groups" arm is nearly a no-op here, since those groups already contribute zero.

```python
def group_advantages(episodes, mode="std", eps=1e-4):
    """mode: 'std' (baseline) | 'center' | 'center_batch'."""
    groups = defaultdict(list)
    for ep in episodes: groups[tuple(ep.prefix)].append(ep)
    out, adv, stds = [], [], []
    for group in groups.values():
        r = np.array([ep.reward for ep in group], dtype=np.float64)
        centred, sd = r - r.mean(), r.std()                 # population std, as upstream
        a = centred / (sd + eps) if mode == "std" else centred
        stds.append(sd); out.extend(group); adv.extend(a.tolist())
    adv = np.array(adv)
    if mode == "center_batch":
        live = np.abs(adv) > 0
        rms = np.sqrt(np.mean(adv[live] ** 2)) if live.any() else 1.0
        adv = adv / (rms + eps)
    out = [dataclasses.replace(ep, reward=float(a)) for ep, a in zip(out, adv)]
    return out, np.array(stds)
```

Before spending money, unit-test that `mode="std"` reproduces upstream's advantages exactly on a saved batch of rewards. Use the same seed list in every arm with a fixed `data_seed`, so question order is not a confound. One nearly free sanity check: with the same seed, arms A and B must log identical step-1 rewards, lengths and text, because step-1 rollouts happen before any update. After the first update the policies diverge, so paired seeds cancel little variance later; treat the seed as a block, not a tight pair. Run every run on the same GPU model, driver, PyTorch version and dtype.

Fix the number of optimizer steps as the pre-declared budget, so both arms see the same questions and make the same number of updates, and report generated tokens and GPU-hours beside it, because the arms may differ in response length. Published Countdown curves are still rising at 200 to 500 steps: Mini-R1 reports about 25% success at 100 steps, 40% at 200 and 50% at 450 on a different stack ([Mini-R1](https://www.philschmid.de/mini-deepseek-r1)). A 300-step study therefore measures early learning speed, not final quality, and must say so. Never extend or shorten one arm only. A collapsed run is a result; keep it.

One design choice needs a sentence in the plan: arm A as "unchanged code" means full fine-tuning in bfloat16, with the rounding caveat above applying equally to both arms. Running the ablation on LoRA instead would give float32 updates and tiny checkpoints but departs from the upstream default. Either is defensible if held fixed and stated.

### Logging

Make one append-only JSONL file per run the source of truth, flushed after every line, with TensorBoard kept for live viewing. Start with `git init`: the working folder is not a repository, and without a commit hash the runs cannot be tied to code. Name each run directory `runs/{arm}_seed{seed}_{timestamp}/` and write the resolved config and a `meta.json` (commit, dirty flag, torch and CUDA versions, GPU name, command line) at start. Build every table and plot from these files by script.

| Group | Per-step fields |
|---|---|
| Rewards (raw) | mean answer reward, mean format reward, fraction with exact format, fraction with an answer block |
| Groups | fraction silent, fraction with at least one correct, fraction all correct, **fraction format-only** (std above 0 but equal answer rewards), histogram of correct count per group |
| Advantages | mean absolute value, RMS, maximum, fraction exactly zero |
| Length | mean, median, 90th percentile, mean for correct against incorrect, fraction hitting the limit |
| Optimisation | pre-clip gradient norm, clipped flag, entropy, learning rate |
| Cost | generated tokens (step and cumulative), rollout seconds, update seconds, peak memory |

The format-only fraction is the most diagnostic number, because that is where the arms assign very different advantages. The clipped flag matters because the arms can sit in different clipping regimes at the same learning rate. Two existing behaviours need fixing: the logged `loss` is the last micro-batch's value only, and all 256 episode texts are written to TensorBoard every step; write a few samples every N steps to JSONL instead.

### Statistics with few seeds

With three seeds per arm the exact permutation test has 20 possible splits, so the smallest two-sided p-value is 0.10 unpaired; three paired differences give 8 sign patterns and a floor of 0.25. A seed-level t-test at 80% power detects only differences of about 3.1 between-seed standard deviations with three seeds, against about 2.0 with five. The between-seed standard deviation for this setup is unpublished, so the three baseline runs will be its first rough estimate. Plan on seeing effects of roughly 6 to 10 points and nothing smaller.

Report every run in a table: arm, seed, final greedy accuracy on the test manifest with a Wilson interval, format rate, mean length and unfinished rate. Give the per-arm mean with minimum and maximum, the three per-seed differences listed individually, and a McNemar p-value per seed labelled as a checkpoint-level result. Draw learning curves with every run as a thin line. The `rliable` library recommends interval estimates and showing all runs ([rliable](https://github.com/google-research/rliable)); with one task and three runs its bootstrap has only 10 distinct resamples, so cite the principle and skip the library. Word the outcome to match the evidence. For a null: "the difference is smaller than the spread between seeds; this design could only have detected differences larger than about M points." For a consistent direction: "arm B was ahead in all 3 seeds; with 3 seeds the smallest attainable two-sided exact p-value is 0.25, so we report a consistent direction, not a significant result." Avoid "std normalisation does not matter" and "B outperforms A".

Commit a one-page plan before the first paid run: hypotheses (final accuracy differs; exact-format rate rises more slowly without the division; response length differs), the single primary metric, arms, seed integers, step count, analysis, and exclusion rules (no early stopping; infrastructure crashes are rerun with the same seed and disclosed). TMLR's bar is that claims are supported by evidence and of interest to some readers, and it warns that a re-run with no generalisable insight may be rejected ([TMLR criteria](https://jmlr.org/tmlr/acceptance-criteria.html)). The mechanism diagnostics are what lift this above a re-run.

### Budget

No step time has been measured for ThinkForge. The only basis is two user reports in [GRPO-Zero issue #7](https://github.com/policy-gradient/GRPO-Zero/issues/7), which work out to about 70 and 86 seconds per step when total wall time is divided by step count; neither is a measurement on a 48 GB card. RunPod lists a 48 GB A6000 at $0.33 per hour ([RunPod pricing](https://www.runpod.io/pricing)), and a third-party tracker puts an AWS g6e.xlarge at $1.861 per hour on demand ([Holori](https://calculator.holori.com/aws/ec2/g6e.xlarge/us-east-1)). Costs below scale linearly with the unmeasured step time.

| Design (arms × seeds × steps) | Total steps | GPU-hours | At $0.33/h | At $1.86/h |
|---|---|---|---|---|
| 2 × 3 × 200 | 1,200 | 23-29 | $8-9 | $43-53 |
| **2 × 3 × 300 (recommended minimum)** | 1,800 | 35-43 | $12-14 | $65-80 |
| 2 × 5 × 300 | 3,000 | 58-72 | $19-24 | $109-133 |
| 3 × 5 × 300 | 4,500 | 88-108 | $29-35 | $163-200 |

On the cheap card money is not the constraint, so upgrade in this order: five seeds per arm (the exact-test floor drops from 0.10 to 0.008), then arm C, then 500 steps. If money runs short, drop arm C, then reduce in-loop evaluation, then cut all unstarted runs to 200 steps and report everything at step 200. Run a 20-step timing pilot first, then alternate arms within each seed so that complete pairs remain if the budget ends early. Chain runs in one script that shuts the instance down at the end, since a rented GPU bills while idle.

## Build order: laptop pieces first, six paid checks last

The order below puts dependency-free, CPU-testable work first and keeps anything that costs money behind tests that are already green.

| Step | Build | Depends on | Needs a GPU |
|---|---|---|---|
| 0 | `git init`; CPU-only PyTorch 2.6 virtual environment; tiny-model fixture; guard `torch.cuda.synchronize()`; JSONL logging and `meta.json` | nothing | no |
| 1 | Safe checker with reason codes and tests (item 2) | step 0 | no |
| 2 | Solver, canonical-key split manifest, Wilson and McNemar code (item 3, offline parts) | step 1, for the property test | no |
| 3 | `rollout` gains `temperature` and `generator`; `seed_everything`; `data_seed` permutation | step 0 | no |
| 4 | Exact resume: checkpoint contents, optimizer override, atomic save, three-process test (item 1) | step 3 | no |
| 5 | Evaluation script with strict and lenient scoring, strata, JSONL output, `--checkpoint none`; fake-rollout test (item 3) | steps 1, 2, 3 | no |
| 6 | LoRA module, injection, adapter save/load, tests; resume test repeated in LoRA mode (item 4) | steps 0, 4 | no |
| 7 | SIGTERM flag, AWS poller, auto-resume wrapper, kill tests (item 5) | step 4 | no |
| 8 | `group_advantages` with three modes, per-step diagnostics, committed plan (item 6 code) | steps 3, 5 | no |
| 9 | GPU checks: 20-step timing; same step twice for determinism; three-process resume on GPU; one deliberate pod interruption; base-model evaluation; short LoRA learning-rate sweep | steps 4-8 | yes |
| 10 | Ablation runs, alternating arms within each seed; final evaluation on the test manifest | step 9 | yes |

Two dependencies are easy to miss. Step 3 comes before resume because the evaluation generator and the seed-derived data order decide what the checkpoint must hold. And the checker comes before the split because the solver and the checker test each other. Before step 9, read PR #14 and the existing LoRA fork and credit them where the approach is the same.

| Item | "Done" means |
|---|---|
| 1. Exact resume | Three-process CPU test passes with exact equality on token ids, batches, loss floats and state hashes; all three negative controls fail; passes for both optimizer settings and in LoRA mode; SIGKILL during a save leaves the previous checkpoint loadable; the same test passes on the rented GPU, or the nondeterministic kernel is identified and documented |
| 2. Safe checker | No `eval` remains in the reward path; the case table passes; disagreements with the frozen old checker fall only in unary sign and trailing newline, with no new-only accepts; property test against the solver passes; parser-failure inputs return reasons without raising; policy choices are written in the README; probes re-run on the pinned Python version |
| 3. Evaluation harness | Committed manifest with dataset hash; disjointness test passes; every test problem solvable; greedy headline with a dedicated evaluation generator; strict and lenient accuracy, strata and reason histogram reported with Wilson intervals; per-problem JSONL saved; fake-rollout test passes; base-model row measured through the same path |
| 4. LoRA | All eight CPU tests pass; trainable count equals 1,870,848 × r on the real config; adapter-only checkpoint loads and resumes exactly; pre-clip gradient norm logged; learning-rate sweep reported for both arms; comparison table (accuracy, peak memory per phase, seconds per phase, checkpoint size) produced with the bfloat16 caveat stated |
| 5. Interruptible training | `latest.pt` on persistent storage at a stated interval; SIGTERM mid-step exits cleanly; restart wrapper survives two forced kills with a final state equal to an uninterrupted run; AWS poller tested against a stub; one real interruption survived on the target provider; RunPod's notice behaviour recorded from that test |
| 6. Ablation | Plan committed before the first paid run; `mode="std"` reproduces upstream advantages exactly; step-1 identity check passes across arms; all runs completed at the pre-declared step count on one GPU type; every run in the results table; per-seed differences, minimum detectable effect and total cost (including pilots and failures) reported; conclusions worded as direction, not significance |

## Conclusion

The research turned up a pattern: in each of the first five items, the hard part is a silent failure and not the feature itself. A resume that loads without error but has moved optimizer state to the wrong device and dtype, an evaluation that quietly steers training through a shared random stream, a merge that quietly rounds away the adapter, a test set that overlaps training, and a checker that accepts a trailing newline all produce runs that finish and numbers that look plausible. That is why each item above is paired with a test designed to fail, such as the negative controls, the randomised-B requirement and the frozen old checker. A test that cannot fail gives no evidence here.

The largest unknowns are empirical and cheap to resolve in step 9: the step time on the rented card, whether 2.6's attention kernels are run-to-run deterministic, how RunPod actually interrupts a pod, how much of the bfloat16 baseline is frozen at learning rate 1e-5, and what the untrained model scores. The last two are results in their own right. If most base weights turn out not to move, the full fine-tuning baseline inherited from upstream is weaker than it looks, and both the LoRA comparison and the ablation should be read, and possibly redesigned, in that light before the larger budget is spent.

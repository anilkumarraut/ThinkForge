# Exact, bit-reproducible checkpoint resume and interruptible training (plain PyTorch 2.6, ThinkForge)

Research date: 2026-12-13. Target: PyTorch 2.6 semantics, single GPU, plain PyTorch.

**Verification labels used on every claim**

- `[DOC]` official documentation page fetched and read this session.
- `[SRC]` source code downloaded at a pinned tag (PyTorch `v2.6.0`, transformers `v4.48.0`, accelerate `v1.3.0`, nanoGPT `master`) and read this session. Quoted code is copied from those files.
- `[REPO]` read in the ThinkForge files (`train.py`, `thinkForge.py`, `optimizer.py`, `qwen2_model.py`, `config.yaml`).
- `[FORUM]` forum / community / vendor blog, lower reliability.
- `[INFER]` my inference from the above. Not executed.
- `[UNVERIFIED]` recalled from memory or seen only in a search snippet; not confirmed against a primary source this session.

**Nothing in this file was executed.** No snippet was run, no training was run, and PyTorch was not installed. Every snippet is a reference sketch the student must test. I could not confirm from `uv.lock` text that the pin is 2.6 (my one grep of the lock file did not hit the version line); the 2.6 pin is taken from the assignment.

---

## 1. What exactly must be saved and restored for an interrupted run to continue identically

### Takeaway
Save, at a step boundary: model weights, the optimizer `state_dict`, the step counter, the global torch CPU RNG state, the global CUDA RNG state, and the data-order state (either the DataLoader generator state plus position, or better, a seed-derived permutation plus the step). In ThinkForge the global CUDA RNG is the critical one, because `torch.multinomial` in `rollout` draws from it on every generated token, including during `evaluate()`.

### Cited Findings

Official guidance

- `[DOC]` "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms." and "results may not be reproducible between CPU and GPU executions, even when using identical seeds." — [Reproducibility notes, 2.6](https://docs.pytorch.org/docs/2.6/notes/randomness.html)
- `[DOC]` "You can use `torch.manual_seed()` to seed the RNG for all devices (both CPU and CUDA)". Python `random.seed(0)` and `np.random.seed(0)` are listed separately for code that uses those RNGs; NumPy `Generator` objects need their own seeding. — [Reproducibility notes, 2.6](https://docs.pytorch.org/docs/2.6/notes/randomness.html)
- `[DOC]` The DataLoader recipe in the same note creates `g = torch.Generator(); g.manual_seed(0)` and passes `generator=g` (plus `worker_init_fn` when workers are used). — [Reproducibility notes, 2.6](https://docs.pytorch.org/docs/2.6/notes/randomness.html)
- `[UNVERIFIED]` The "Saving and loading a general checkpoint" tutorial saves `epoch`, `model_state_dict`, `optimizer_state_dict` and `loss` in one dict and does not mention RNG state. I did not fetch this page this session. — [Tutorial](https://pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html)

RNG state APIs (source)

- `[SRC]` `torch.cuda.get_rng_state(device)` returns `torch.cuda.default_generators[idx].get_state()`; `get_rng_state_all()` returns a list with one tensor per device; `set_rng_state` / `set_rng_state_all` call `default_generator.set_state(...)`. — [torch/cuda/random.py @ v2.6.0, lines 23-78](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/cuda/random.py)
- `[SRC]` `torch.Generator` exposes `get_state`, `set_state`, and pickling via `__reduce__` / `__setstate__`. The pickle state is the tuple `(initial_seed, offset or None, get_state())`, and the offset is included only for non-CPU generators. — [torch/csrc/Generator.cpp @ v2.6.0, lines 254-313](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/csrc/Generator.cpp)

What ThinkForge consumes

- `[REPO]` `train.py` line 68-69: `torch.set_default_device(device)` then `torch.random.manual_seed(seed)`. Line 84: `generator = torch.Generator(device=device)` is never seeded and is passed to a `shuffle=True` DataLoader.
- `[REPO]` `thinkForge.py` line 64: `next_token = torch.multinomial(probs, num_samples=1)` with no `generator=` argument, so it draws from the global RNG of the device `probs` lives on (CUDA in real runs).
- `[REPO]` `train.py` line 163-164: `evaluate()` runs every `eval_interval` (10) steps and calls the same `rollout`, so evaluation also advances the global CUDA RNG.
- `[REPO]` `countdown_task.py` has no match for `random`, `np.`, `shuffle` or `seed`. `thinkForge.py` and `train.py` use NumPy only for `np.mean` / `np.std`. Python `random` and NumPy RNG are not used by the training path.
- `[REPO]` The KV cache buffers and `inv_freq` are registered with `persistent=False` (`qwen2_model.py` lines 113-114, 212), so they are not in `model.state_dict()` and need no checkpointing.

Reference designs

- `[SRC]` Hugging Face Trainer saves `{"python": random.getstate(), "numpy": np.random.get_state(), "cpu": torch.random.get_rng_state(), "cuda": torch.cuda.random.get_rng_state()}` (uses `get_rng_state_all()` only in distributed mode). — [transformers/trainer.py @ v4.48.0, `_save_rng_state`](https://github.com/huggingface/transformers/blob/v4.48.0/src/transformers/trainer.py)
- `[SRC]` Accelerate saves `random.getstate()`, `np.random.get_state()`, `torch.get_rng_state()`, `torch.cuda.get_rng_state_all()`. — [accelerate/checkpointing.py @ v1.3.0, lines 148-156](https://github.com/huggingface/accelerate/blob/v1.3.0/src/accelerate/checkpointing.py)
- `[SRC]` nanoGPT saves only `model`, `optimizer`, `model_args`, `iter_num`, `best_val_loss`, `config`. It stores no RNG state, so it is a resume design but not an exact-resume design. — [nanoGPT/train.py](https://github.com/karpathy/nanoGPT/blob/master/train.py)

### Inferences

- `[INFER]` Minimum checkpoint contents for ThinkForge:

  | Item | Why | Needed for ThinkForge |
  |---|---|---|
  | `model.state_dict()` | weights | yes |
  | `optimizer.state_dict()` | Adam moments and per-parameter step count | yes |
  | `step` (global) | loop position, `eval_interval` and `ckpt_save_interval` alignment | yes |
  | `torch.cuda.get_rng_state_all()` | `torch.multinomial` sampling in rollouts and eval | yes, the critical one |
  | `torch.get_rng_state()` (CPU) | any CPU-side torch randomness | cheap, save it |
  | data-order state | which questions come next | yes (see section 3) |
  | `random.getstate()`, NumPy state | only if code uses them | not used today; optional |
  | config snapshot, torch version, GPU name | to refuse or warn on a mismatched resume | recommended |
  | TensorBoard run directory name | `train.py` line 74-75 builds the log dir from the current time, so a resume would otherwise start a new run | recommended |

- `[INFER]` Order matters on restore. Build the model, optimizer and dataset first, then restore RNG states last, immediately before entering the loop, so nothing between restore and the first step consumes random numbers.
- `[INFER]` Checkpoint only at a step boundary: after `optimizer.step()`, after the evaluation for that step if one is due, and after logging. An exact resume from the middle of a rollout or of the micro-batch gradient accumulation is not practical; work since the last boundary is simply redone, and redone identically.
- `[INFER]` Because evaluation consumes the same global CUDA RNG as training, the resumed run must evaluate on the same steps. Restoring `step` exactly is enough. A cleaner design gives `evaluate()` its own seeded generator, but `torch.multinomial` would then need an explicit `generator=` argument in `rollout`, which is a code change the student can weigh.
- `[INFER]` The KV cache is rebuilt per rollout (`init_kv_cache` / `del_kv_cache`), so no rollout state survives a step boundary.

### Gaps

- The general-checkpoint tutorial was not fetched; its content above is from memory.
- The exact tensor layout of a CUDA generator's `get_state()` was not read. `[UNVERIFIED]` It is a small CPU byte tensor holding seed and Philox offset.
- An unseeded `torch.Generator` `[UNVERIFIED]` starts from a fixed built-in default seed, which would make the current shuffle order deterministic but independent of `random_seed` in `config.yaml`. Seed it explicitly rather than relying on this.

---

## 2. How `Optimizer.load_state_dict` places state tensors in 2.6, and what that means for `MemoryEfficientAdamW`

### Takeaway
In 2.6, `load_state_dict` casts every floating-point state tensor except `step` to the parameter's **dtype and device**. For `MemoryEfficientAdamW` with `enabled=True` that would move `exp_avg` / `exp_avg_sq` to the GPU and downcast them from float32 to bfloat16, which breaks both the memory saving and exactness. The subclass must override `load_state_dict` and re-attach its own state.

### Cited Findings

- `[SRC]` The cast policy, quoted from [torch/optim/optimizer.py @ v2.6.0, lines 737-765](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/optimizer.py#L737-L765):

  ```python
      def _process_value_according_to_param_policy(
          param: torch.Tensor,
          value: torch.Tensor,
          param_id: int,
          param_groups: List[Dict[Any, Any]],
          key: Hashable = None,
      ) -> torch.Tensor:
          # Floating-point types are a bit special here. They are the only ones
          # that are assumed to always match the type of params.
          # Make sure state['step'] is not casted https://github.com/pytorch/pytorch/issues/74424
          # UNLESS fused or capturable, see note [special device hosting for step]
          fused = False
          capturable = False
          assert param_groups is not None
          for pg in param_groups:
              if param_id in pg["params"]:
                  fused = pg["fused"] if "fused" in pg else False
                  capturable = pg["capturable"] if "capturable" in pg else False
                  break
          if key == "step":
              if capturable or fused:
                  return value.to(dtype=torch.float32, device=param.device)
              else:
                  return value
          else:
              if param.is_floating_point():
                  return value.to(dtype=param.dtype, device=param.device)
              else:
                  return value.to(device=param.device)
  ```

- `[SRC]` How `load_state_dict` applies it, quoted from [the same file, lines 893-934](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/optimizer.py#L893-L934):

  ```python
          def _cast(param, value, param_id=None, param_groups=None, key=None):
              r"""Make a deep copy of value, casting all tensors to device of param."""
              if isinstance(value, torch.Tensor):
                  return Optimizer._process_value_according_to_param_policy(
                      param, value, param_id, param_groups, key
                  )
              elif isinstance(value, dict):
                  return {
                      k: _cast(
                          param, v, param_id=param_id, param_groups=param_groups, key=k
                      )
                      for k, v in value.items()
                  }
              ...
          state: DefaultDict[torch.Tensor, Dict[Any, Any]] = defaultdict(dict)
          for k, v in state_dict["state"].items():
              if k in id_map:
                  param = id_map[k]
                  state[param] = _cast(
                      param, v, param_id=k, param_groups=state_dict["param_groups"]
                  )
              else:
                  state[k] = v
          ...
          param_groups = [update_group(g, ng) for g, ng in zip(groups, saved_groups)]
          self.__setstate__({"state": state, "param_groups": param_groups})
  ```

- `[SRC]` `_cast` calls the policy as `Optimizer._process_value_according_to_param_policy(...)`, naming the base class explicitly. Overriding that static method in a subclass therefore has no effect. — same lines as above.
- `[SRC]` `load_state_dict` validates only the number of groups and the number of params per group, and pairs saved state with current params purely by position (`id_map` zips saved ids with current params in order). — [lines 867-891](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/optimizer.py#L867-L891)
- `[SRC]` `AdamW.__setstate__` converts a non-tensor `step` into a tensor after loading — [torch/optim/adamw.py @ v2.6.0, lines 109-130](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/adamw.py#L109-L130):

  ```python
              for p in group["params"]:
                  p_state = self.state.get(p, [])
                  if len(p_state) != 0 and not torch.is_tensor(p_state["step"]):
                      step_val = float(p_state["step"])
                      p_state["step"] = (
                          torch.tensor(
                              step_val,
                              dtype=_get_scalar_dtype(is_fused=fused),
                              device=p.device,
                          )
                          if group["capturable"] or group["fused"]
                          else torch.tensor(step_val, dtype=_get_scalar_dtype())
                      )
  ```

- `[SRC]` Stock AdamW creates `exp_avg` / `exp_avg_sq` with `torch.zeros_like(p, memory_format=torch.preserve_format)`, so they share the parameter's dtype and device, and keeps `step` as a 0-dim tensor that the single-tensor path reads through `_get_value(step_t)` (`x.item()`). — [adamw.py lines 161-182, 461](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/adamw.py#L161-L182); [`_get_value` in optimizer.py](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/optimizer.py)
- `[REPO]` `MemoryEfficientAdamW.step` (enabled path) stores `state["step"] = 0` as a Python int and creates `exp_avg` / `exp_avg_sq` with `device="cpu"`, `pin_memory=self.pin_memory`, `dtype=torch.float32` (`optimizer.py` lines 66-78). Bias correction uses `beta1**step` in Python floats (lines 157-159).
- `[REPO]` `config.yaml` currently has `memory_efficient_adamw: false`, so today's runs use the stock AdamW path through `super().step()`.

### Inferences

- `[INFER]` With `enabled=False` (current config), the stock round trip is lossless: state tensors are already in the parameter's dtype and device, so the cast is a no-op in value. `step` is a float32 tensor holding an exact integer and is read with `.item()`, so the arithmetic is the same before and after a reload.
- `[INFER]` With `enabled=True`, a naive `optimizer.load_state_dict(sd)` goes wrong in three ways:
  1. `exp_avg` and `exp_avg_sq` are cast to bfloat16 on the GPU. Precision is lost, so the run is no longer identical to the uninterrupted one.
  2. Roughly 2 x 3B x 2 bytes, about 12 GB, of extra GPU memory is allocated, which may run out of memory. The custom `step` would then keep operating on those GPU tensors (`.to(param_device)` returns the same tensor), so the CPU-offload design is silently disabled.
  3. `AdamW.__setstate__` turns the Python int `step` into a float32 tensor. The custom `step` then computes `beta1**step` in float32 tensor arithmetic instead of Python double arithmetic, which changes the bias correction in the low bits. Whether `param.addcdiv_(..., value=-step_size)` even accepts the resulting tensor was not tested.
- `[INFER]` Recommended subclass override: let the base class restore only `param_groups`, then attach per-parameter state by hand so nothing passes through the cast. Sketch (untested):

  ```python
  def load_state_dict(self, state_dict):
      if not self.enabled:
          return super().load_state_dict(state_dict)
      # Base class restores hyperparameters; empty state means nothing is cast.
      super().load_state_dict(
          {"state": {}, "param_groups": state_dict["param_groups"]}
      )
      params = [p for g in self.param_groups for p in g["params"]]
      for idx, saved in state_dict["state"].items():
          new = {"step": int(saved["step"])}          # keep a Python int
          for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
              if k in saved:
                  t = saved[k].to(device="cpu", dtype=torch.float32)
                  new[k] = t.pin_memory() if self.pin_memory else t
          self.state[params[idx]] = new
  ```

  This relies on `state_dict()` numbering parameters sequentially across groups, which matches how `id_map` is built (positional zip) in the quoted `load_state_dict`.
- `[INFER]` No `state_dict()` override is needed for saving: CPU float32 tensors serialise as they are. Pinned-ness is not preserved by `torch.save` / `torch.load`, which is why the override re-pins.
- `[INFER]` Always pass `map_location="cpu"` to `torch.load`. Without it, tensors are restored to the device they were saved from, which on a 3B model would briefly hold a second copy of the weights and optimizer state on the GPU.
- `[INFER]` Add `enabled` to the checkpoint metadata and refuse to resume if it differs. A checkpoint written with one setting has state in a different dtype and location than the other setting expects.

### Gaps

- None of the three failure modes for `enabled=True` was reproduced by running code; they follow from reading the source.
- `[UNVERIFIED]` `pin_memory=True` allocation probably fails on a CPU-only PyTorch build, so the CPU test should run with `enabled=False`, or with `enabled=True, pin_memory=False`.
- I did not check whether later PyTorch versions changed the cast policy; this is 2.6 only.

---

## 3. Resuming a shuffled DataLoader mid-epoch

### Takeaway
The simplest correct design is to stop depending on generator state: derive the epoch permutation from `(seed, epoch)` with a CPU generator, and treat the global step as the position. Saving the generator state and skipping batches also works but has two traps: iterator creation itself consumes the generator, and the state must be captured before the iterator is built.

### Cited Findings

- `[SRC]` `RandomSampler.__iter__` draws the whole permutation from the generator when iteration starts — [torch/utils/data/sampler.py @ v2.6.0, lines 176-201](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/utils/data/sampler.py#L176-L201):

  ```python
      def __iter__(self) -> Iterator[int]:
          n = len(self.data_source)
          if self.generator is None:
              seed = int(torch.empty((), dtype=torch.int64).random_().item())
              generator = torch.Generator()
              generator.manual_seed(seed)
          else:
              generator = self.generator
          ...
          else:
              for _ in range(self.num_samples // n):
                  yield from torch.randperm(n, generator=generator).tolist()
  ```

- `[SRC]` With `shuffle=True`, DataLoader builds `RandomSampler(dataset, generator=generator)` using the generator passed to the DataLoader. — [torch/utils/data/dataloader.py @ v2.6.0, line 383](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/utils/data/dataloader.py#L383)
- `[SRC]` Creating any DataLoader iterator draws one number from the loader's generator, even with `shuffle=False` and zero workers — [dataloader.py @ v2.6.0, lines 672-676](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/utils/data/dataloader.py#L672-L676):

  ```python
          self._sampler_iter = iter(self._index_sampler)
          self._base_seed = (
              torch.empty((), dtype=torch.int64)
              .random_(generator=loader.generator)
              .item()
          )
  ```

- `[SRC]` Hugging Face Trainer resumes mid-epoch by restoring RNG state and skipping already-seen batches with `skip_first_batches(epoch_dataloader, steps_trained_in_current_epoch)`; `ignore_data_skip` turns that off. — [transformers/trainer.py @ v4.48.0, lines 2383-2466](https://github.com/huggingface/transformers/blob/v4.48.0/src/transformers/trainer.py)
- `[REPO]` `train.py` line 109 iterates `enumerate(train_dataloader, start=1)` once, so a run is at most one epoch, and `max_steps: 500` stops it earlier. Batch size is `num_questions_per_batch` (32).

### Inferences

- `[INFER]` Pitfalls of the current setup:
  - The CUDA-device generator works only because `torch.set_default_device("cuda")` makes `torch.randperm` and `torch.empty` allocate on CUDA. In a CPU test with `device="cpu"` it becomes a CPU generator and yields a different permutation. That is fine for a resume test, but it means data order is device-dependent.
  - If a DataLoader is ever built with `generator=None` under a CUDA default device, the `_base_seed` draw quoted above comes from the **global** CUDA RNG and silently shifts the rollout sampling stream. Always pass a dedicated generator to every DataLoader, as `train.py` already does for both loaders.
  - With the "save generator state" approach, the state must be captured before `iter(dataloader)`, because the permutation is drawn at the first `next()` and the base seed at iterator creation. State captured mid-epoch describes the generator after the permutation, which cannot regenerate it.
- `[INFER]` Option comparison:

  | Option | How | Verdict |
  |---|---|---|
  | A. Seed-derived permutation | `perm = torch.randperm(n, generator=torch.Generator(device="cpu").manual_seed(seed + epoch))`; batch `k` is `perm[k*B:(k+1)*B]`; resume from `step` | Recommended. No generator state in the checkpoint, device-independent, trivially testable |
  | B. Save permutation in checkpoint | store the `perm` tensor plus position | Fine. Slightly larger checkpoint, robust even if the seed logic changes |
  | C. Save generator state, re-create iterator, skip batches | `g.get_state()` before `iter()`, then `set_state` and skip `k` batches | Works (HF pattern). Skipping still tokenises skipped batches, and it is easy to capture state at the wrong moment |
  | D. Custom resumable sampler | `Sampler` with its own `state_dict` | More code than A for the same result |

- `[INFER]` Sketch of option A that keeps the DataLoader (untested):

  ```python
  from torch.utils.data import Subset

  cpu_gen = torch.Generator(device="cpu").manual_seed(seed + epoch)
  perm = torch.randperm(len(train_dataset), generator=cpu_gen, device="cpu").tolist()
  remaining = perm[start_step * NUM_QUESTIONS_PER_BATCH:]   # start_step = steps already done
  loader = DataLoader(
      Subset(train_dataset, remaining),
      shuffle=False,
      batch_size=NUM_QUESTIONS_PER_BATCH,
      collate_fn=CountdownTasksDataset.collate_fn,
      generator=torch.Generator(device=device),   # keeps _base_seed off the global RNG
  )
  for step, batch in enumerate(loader, start=start_step + 1):
      ...
  ```

  Note `device="cpu"` on `randperm`: under a CUDA default device, `randperm` would otherwise allocate on CUDA and reject a CPU generator.
- `[INFER]` Switching to option A changes the data order relative to runs made with the current code. That is acceptable only if no earlier run needs to be reproduced.

### Gaps

- The interaction between a CPU generator and `torch.randperm` under `set_default_device("cuda")` (the need for `device="cpu"`) is inferred, not tested.
- Multi-epoch behaviour was not examined because the current loop runs at most one epoch.

---

## 4. Limits of determinism on GPU, and what tolerance a resume test should use

### Takeaway
Bit-exact resume is a realistic goal only on the same machine class: same GPU model, driver, CUDA libraries and PyTorch build. PyTorch explicitly does not promise identical results across platforms or releases. Because rollouts sample tokens, a one-bit difference in a logit eventually flips a sampled token and the runs diverge completely, so the test should be exact equality, not a loose tolerance.

### Cited Findings

- `[DOC]` `torch.use_deterministic_algorithms(True)` makes PyTorch "use deterministic algorithms instead of nondeterministic ones where available" and "throw an error if an operation is known to be nondeterministic (and without a deterministic alternative)". — [Reproducibility notes, 2.6](https://docs.pytorch.org/docs/2.6/notes/randomness.html)
- `[DOC]` "A handful of CUDA operations are nondeterministic if the CUDA version is 10.2 or greater, unless the environment variable CUBLAS_WORKSPACE_CONFIG=:4096:8 or CUBLAS_WORKSPACE_CONFIG=:16:8 is set." Without it, `torch.mm`, `torch.mv` and `torch.bmm` on CUDA tensors raise `RuntimeError` in deterministic mode. — [torch.use_deterministic_algorithms, 2.6](https://docs.pytorch.org/docs/2.6/generated/torch.use_deterministic_algorithms.html)
- `[DOC]` In that page's lists: `torch.index_add()` on CUDA, `scatter_add_()` on CUDA, `torch.gather()` on a CUDA tensor requiring grad, and `index_put()` with `accumulate=False` are in the "made deterministic" list. `torch.cumsum()` on CUDA with floating dtype, `torch.bincount()` on CUDA with weights, `CTCLoss` backward and `EmbeddingBag` `mode='max'` backward are in the "raises RuntimeError" list. — [torch.use_deterministic_algorithms, 2.6](https://docs.pytorch.org/docs/2.6/generated/torch.use_deterministic_algorithms.html)
- `[DOC]` `torch.multinomial` and `scaled_dot_product_attention` appear in neither list on the 2.6 page. — [torch.use_deterministic_algorithms, 2.6](https://docs.pytorch.org/docs/2.6/generated/torch.use_deterministic_algorithms.html)
- `[DOC]` `torch.backends.cudnn.benchmark = False` "causes cuDNN to deterministically select an algorithm"; `cudnn.deterministic = True` controls only cuDNN behaviour, unlike `use_deterministic_algorithms`. — [Reproducibility notes, 2.6](https://docs.pytorch.org/docs/2.6/notes/randomness.html)
- `[DOC]` `torch.utils.deterministic.fill_uninitialized_memory` defaults to `True` and fills uninitialised memory with a known value when deterministic mode is on, at some performance cost. — [Reproducibility notes, 2.6](https://docs.pytorch.org/docs/2.6/notes/randomness.html)
- `[DOC]` 2.6 `scaled_dot_product_attention`: with CUDA and cuDNN the operator "may select a nondeterministic algorithm to increase performance"; the mitigation given is "setting torch.backends.cudnn.deterministic = True". It has three implementations (FlashAttention-2, Memory-Efficient Attention, a C++ implementation), "attempts to automatically select the most optimal implementation based on the inputs", and "the output of this function may be different depending on what backend kernel is chosen." — [scaled_dot_product_attention, 2.6](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.scaled_dot_product_attention.html)
- `[DOC]` The current reproducibility note (page created May 2026, so describing a release later than 2.6) adds an SDPA section: the math backend "Uses standard PyTorch operators (matmul, softmax)" and is deterministic under `use_deterministic_algorithms`; for the flash backend "The backward pass uses non-deterministic atomic operations by default" and `use_deterministic_algorithms(True, warn_only=False)` "enables a deterministic backward implementation"; `torch.nn.attention.sdpa_kernel()` can "restrict which backends SDPA may use". — [Reproducibility notes, current](https://docs.pytorch.org/docs/main/notes/randomness.html)
- `[REPO]` `qwen2_model.py` lines 139 and 148 call `torch.nn.functional.scaled_dot_product_attention`; line 263 uses `torch.utils.checkpoint.checkpoint_sequential`; `thinkForge.py` runs the forward pass under `torch.autocast(dtype=bfloat16)` and casts logits to float32 before the loss.

### Inferences

- `[INFER]` Suggested determinism setup for a resume-verification run on GPU (set the environment variable before Python starts):

  ```python
  # shell: export CUBLAS_WORKSPACE_CONFIG=:4096:8
  torch.use_deterministic_algorithms(True)      # consider warn_only=True for a first pass
  torch.backends.cudnn.benchmark = False
  torch.backends.cudnn.deterministic = True
  ```

  If deterministic mode raises on some op in the model, the error names the op; that is useful information in itself.
- `[INFER]` SDPA is the main open risk in 2.6. The later docs say the flash backward pass is nondeterministic by default and that a deterministic variant is enabled by the flag, but that describes a newer release. Whether 2.6 has that deterministic variant is not established. Two ways to settle it for this code: run the same update step twice from the same state on the target GPU and compare gradients bit for bit; or force the math backend with `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)` for the verification run, accepting higher memory use.
- `[INFER]` `torch.multinomial` on CUDA is deterministic given identical RNG state and bit-identical `probs`; it is not listed as nondeterministic. The practical consequence is amplification, not noise: sampling is exact only if every upstream logit is exact.
- `[INFER]` Autocast and bfloat16 are deterministic by themselves (lower precision is not randomness), but they make results more sensitive to kernel choice: a different attention or matmul kernel changes rounding, and bfloat16 has few mantissa bits.
- `[INFER]` `checkpoint_sequential` recomputes forward segments during backward. With deterministic kernels the recomputation matches; with a nondeterministic kernel it is one more place where differences enter.
- `[INFER]` Across GPU models, driver versions, cuDNN/cuBLAS versions or PyTorch builds, do not expect bit-equality. The docs' "not guaranteed across ... different platforms" covers this. A preempted spot job that restarts on a different GPU model will therefore resume correctly but not bit-identically.
- `[INFER]` Tolerances to use:
  - CPU resume test (section 6): exact. `torch.equal` on every tensor, identical sampled token ids, identical loss floats.
  - GPU, same pod, deterministic settings: expect exact; treat any mismatch as a bug or as kernel nondeterminism to track down.
  - GPU, different hardware: only the first step after resume is comparable. Compare its loss and grad norm loosely (for example relative 1e-2 in bfloat16; this number is a judgement, not a sourced value). After the first differing sampled token, trajectories are unrelated and no tolerance is meaningful; compare training curves statistically instead.

### Gaps

- I found no primary source stating whether `torch.multinomial` on CUDA or the 2.6 flash/memory-efficient SDPA kernels are run-to-run deterministic. The search for a GitHub issue on SDPA determinism returned only docs and forum threads; forum threads were not read in full.
- No source gives a recommended numeric tolerance for bfloat16 resume tests.
- Which SDPA backend ThinkForge actually selects on the target GPU (it depends on mask arguments and dtype) was not determined.

---

## 5. Writing checkpoints safely

### Takeaway
Write to a temporary file in the same directory, flush and fsync, then `os.replace` onto the final name, so a kill during the write never destroys the previous good checkpoint. Keep the checkpoint to tensors and plain Python containers so it loads under the 2.6 default `weights_only=True`. Expect roughly 18-19 GB per full checkpoint with stock AdamW and about 31 GB with the CPU float32 optimizer state.

### Cited Findings

- `[DOC]` "Starting in version 2.6, `torch.load` will use `weights_only=True` if the `pickle_module` argument is not passed." — [Serialization notes, 2.6](https://docs.pytorch.org/docs/2.6/notes/serialization.html)
- `[DOC]` `weights_only=True` restricts the unpickler to what is "required for `state_dicts` of plain `torch.Tensors` as well as some other primitive types", and it "is not allowed to dynamically import anything during unpickling". Error text: "Can only build Tensor, Parameter, OrderedDict or types allowlisted via `add_safe_globals`". — [Serialization notes, 2.6](https://docs.pytorch.org/docs/2.6/notes/serialization.html)
- `[DOC]` NumPy types need explicit allow-listing, for example "`{add_}safe_globals([type(np.dtype(np.float32))])`"; `torch.serialization.get_unsafe_globals_in_checkpoint` lists globals in a file that are not yet allow-listed. — [Serialization notes, 2.6](https://docs.pytorch.org/docs/2.6/notes/serialization.html)
- `[SRC]` Default allow-list in 2.6 includes `collections.OrderedDict`, `collections.Counter`, `torch.Size`, `torch.device`, `bytearray`, `set`, `complex`, the `torch._utils._rebuild_*` tensor functions, dtypes and storages. A grep of the file for `Generator` found no match, so a pickled `torch.Generator` object is not allow-listed. The file comments that NumPy functions are deliberately not allow-listed by default. — [torch/_weights_only_unpickler.py @ v2.6.0, lines 149-220](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/_weights_only_unpickler.py#L149-L220)
- `[DOC]` "Since PyTorch 1.6.0, `torch.save` defaults to returning an uncompressed ZIP64 archive", with each storage stored as a separate file under `data/`. — [Serialization notes, 2.6](https://docs.pytorch.org/docs/2.6/notes/serialization.html)
- `[UNVERIFIED]` Python docs for `os.replace`: on success the rename is atomic (a POSIX requirement), and it can fail if source and destination are on different filesystems. Not fetched this session. — [os.replace](https://docs.python.org/3/library/os.html#os.replace)
- `[REPO]` `train.py` line 186-188 writes `ckpt_{step:06d}.pt` directly with `torch.save(model.state_dict(), output_file)` every `ckpt_save_interval` (100) steps; `from_pretrained` loads the base weights with `safetensors.torch` (`qwen2_model.py` line 337).

### Inferences

- `[INFER]` Keep everything in the checkpoint weights-only-safe:
  - RNG: store `generator.get_state()` tensors and `torch.cuda.get_rng_state_all()` (a list of tensors), not `torch.Generator` objects.
  - Python `random.getstate()` is a tuple of ints and `None`, which are primitives.
  - NumPy `np.random.get_state()` contains an `ndarray`; convert it (`torch.from_numpy(...)` or `.tolist()`) or leave NumPy state out, since ThinkForge does not use it.
  - Config as a plain dict of str/int/float/list.
- `[INFER]` Atomic save sketch (untested; POSIX semantics, which is what the Linux pods provide):

  ```python
  def save_checkpoint_atomic(obj, path):
      path = Path(path)
      tmp = path.with_name(path.name + ".tmp")
      with open(tmp, "wb") as f:
          torch.save(obj, f)
          f.flush()
          os.fsync(f.fileno())
      os.replace(tmp, path)                       # same directory => same filesystem
      dir_fd = os.open(path.parent, os.O_RDONLY)  # persist the rename itself (POSIX only)
      try:
          os.fsync(dir_fd)
      finally:
          os.close(dir_fd)
  ```

  The temp file must be in the destination directory; `os.replace` across filesystems is not atomic and may fail. On a network volume, fsync cost and guarantees depend on the filesystem.
- `[INFER]` Load sketch (untested):

  ```python
  ckpt = torch.load(path, map_location="cpu", weights_only=True)
  model.load_state_dict(ckpt["model"])
  optimizer.load_state_dict(ckpt["optimizer"])
  start_step = ckpt["step"]
  # ... build data loader from start_step ...
  torch.set_rng_state(ckpt["rng"]["torch_cpu"])
  torch.cuda.set_rng_state_all(ckpt["rng"]["torch_cuda"])   # last, right before the loop
  ```

- `[INFER]` Size estimate, assuming about 3.09B parameters for Qwen2.5-3B (parameter count from memory, `[UNVERIFIED]`):
  - Weights in bfloat16: 3.09B x 2 bytes, about 6.2 GB.
  - Stock AdamW state (two bfloat16 tensors per parameter): about 12.4 GB. Full checkpoint about 18.5 GB.
  - `MemoryEfficientAdamW` enabled (two float32 tensors per parameter): about 24.7 GB. Full checkpoint about 31 GB.
  - RNG state, step and config are negligible.
- `[INFER]` Retention policy: one `latest.pt` overwritten atomically at a short interval, plus weights-only milestones (about 6.2 GB each) at a long interval for evaluation and sharing. Full resumable state is only needed for the newest one or two checkpoints. A simple two-slot rotation (`latest.pt`, `previous.pt`) protects against a checkpoint that is complete on disk but logically bad.
- `[INFER]` Load-time memory: `torch.load(map_location="cpu")` needs the whole file in host RAM (18-31 GB) on top of the model. Saving model and optimizer as two files, loading and freeing one at a time, halves the peak. `mmap=True` is another option on Linux.
- `[INFER]` safetensors versus `torch.save`: safetensors stores a flat name-to-tensor map and executes no code on load, which suits the weights-only milestones and matches how the base model is already loaded. It cannot hold the nested optimizer state dict or mixed Python values without flattening. Using safetensors for milestones and `torch.save` with `weights_only=True` loading for the resumable checkpoint is a reasonable split; using `torch.save` for both is also fine and needs no new code path.
- `[INFER]` Write time for 18.5 GB is tens of seconds on local NVMe and can be minutes on network storage (estimate, not measured). This matters for the preemption window in section 7.

### Gaps

- `mmap=True` behaviour and limits were not confirmed; the serialization page text I retrieved only covered default mmap flags.
- Whether Qwen2.5-3B ties input and output embeddings in this implementation (which would affect whether the tensor appears once or twice in the state dict) was not checked.
- Checkpoint write speed on RunPod volumes was not measured or sourced.

---

## 6. Testing resume without a GPU

### Takeaway
Use a tiny randomly initialised model of the same class on CPU and compare three separate processes: A runs 2N steps; B runs N steps and saves; C loads and runs N more. A and C must match exactly on the per-step loss sequence, the sampled token ids, and a hash of the final weights and optimizer state. Add a negative control that skips RNG restore and confirm the test fails.

### Cited Findings

- `[DOC]` Results "may not be reproducible between CPU and GPU executions", so a CPU test validates the save/restore logic, not GPU numerical determinism. — [Reproducibility notes, 2.6](https://docs.pytorch.org/docs/2.6/notes/randomness.html)
- `[REPO]` Places where the current code assumes CUDA and that a CPU test must route around: `train.py` line 132 `torch.cuda.synchronize()`; `thinkForge.py` line 81 `torch.cuda.empty_cache()`; `Transformer.from_pretrained` requires a pretrained directory; `evaluate()` uses the full test split.
- `[REPO]` `torch.autocast(device_type=device.type, dtype=dtype)` already takes the device type from the `device` argument (`thinkForge.py` lines 61, 192), and `rollout` / `update_policy` take `device` and `dtype` as parameters, so they can be called with CPU directly.
- `[SRC]` HF Trainer and Accelerate both treat "restore RNG states plus skip seen batches" as the resume contract, which is what this test checks end to end. — [transformers/trainer.py @ v4.48.0](https://github.com/huggingface/transformers/blob/v4.48.0/src/transformers/trainer.py); [accelerate/checkpointing.py @ v1.3.0](https://github.com/huggingface/accelerate/blob/v1.3.0/src/accelerate/checkpointing.py)

### Inferences

- `[INFER]` Test design:
  1. Tiny config: same `Transformer` class with for example 2 layers, hidden size 64, the real tokenizer vocabulary or a reduced one, `max_gen_len` around 16, `num_questions_per_batch` 2, `batch_size` 4, N = 3. Construct with random init from a fixed seed instead of `from_pretrained`.
  2. Process A: seed, run 2N steps, write `a.json` (per-step loss, grad norm, sampled token ids) and `a_final.pt`.
  3. Process B: same seed, run N steps, save the checkpoint, exit.
  4. Process C: new interpreter, load the checkpoint, run steps N+1..2N, write `c.json` and `c_final.pt`.
  5. Assert that A's records for steps N+1..2N equal C's exactly, and that final model tensors and optimizer state tensors are `torch.equal`.
  Separate processes matter: an in-process "resume" can pass while relying on state that was never saved.
- `[INFER]` What to compare, strongest signal first:
  - Sampled token ids per step (`episode.generated_token_ids`). This is the most sensitive check of RNG and data-order restore.
  - Batch identity per step (the question prefixes), which isolates data-order bugs from RNG bugs.
  - Loss, grad norm and entropy as exact floats (`float.hex()` or `==`), not rounded strings.
  - SHA-256 over the bytes of every model tensor in sorted key order, and the same for optimizer state. In bfloat16, hash via `t.view(torch.int16)` or `t.float()` bytes, since NumPy has no bfloat16 dtype.
- `[INFER]` Negative controls give the test power. Each of these should make it fail: skip restoring the CUDA/CPU RNG; skip restoring the optimizer; resume with the step off by one; restore RNG before building the DataLoader iterator when using the generator-state approach.
- `[INFER]` Include an evaluation call inside the tested window (set `eval_interval` to 2 with a 2-question test set) because evaluation consumes the global RNG in this codebase; a resume bug that misaligns eval steps would otherwise go unseen.
- `[INFER]` Run the same test for both optimizer settings: `memory_efficient_adamw: false`, and `true` with `pin_memory=False` on CPU. The second exercises the custom `load_state_dict` from section 2.
- `[INFER]` CPU-test hygiene: fix `torch.set_num_threads` to the same value in all three processes; guard `torch.cuda.synchronize()` behind `device.type == "cuda"`; use `dtype=float32` first, then optionally bfloat16 under CPU autocast.
- `[INFER]` If a GPU is available later, repeat the same three-process test on it with the settings from section 4. A pass there is the real evidence for bit-exact GPU resume; a CPU pass alone is not.

### Gaps

- `[UNVERIFIED]` CPU autocast with bfloat16 is supported for the ops this model uses; not checked this session.
- `[UNVERIFIED]` `torch.cuda.synchronize()` raises on a CPU-only build while `torch.cuda.empty_cache()` is a no-op; not checked this session.
- Whether `Transformer` can be constructed with random weights without `from_pretrained` (the constructor is called under `torch.device("meta")` there) was not examined in detail.

---

## 7. Interruptible training: RunPod, AWS Spot, and recommended patterns

### Takeaway
Plan for no usable warning. AWS documents a two-minute notice readable from instance metadata; RunPod's own material says spot pods "can be interrupted without notice", and the only figure found for a grace period (about 5 seconds) is an unconfirmed community post. One ThinkForge step plus an 18 GB write will not fit in either window reliably, so frequent periodic checkpoints to persistent storage are the real protection, and a SIGTERM handler is a best-effort extra.

### Cited Findings

AWS Spot

- `[DOC]` "A Spot Instance interruption notice is a warning that is issued two minutes before Amazon EC2 stops or terminates your Spot Instance." With hibernation there is no two-minute warning. "We recommend that you check for these interruption notices every 5 seconds." "Interruption notices are emitted on a best effort basis." — [AWS: Spot Instance interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)
- `[DOC]` IMDSv2 read, as given in the AWS page:

  ```bash
  TOKEN=`curl -X PUT "http://169.254.169.254/latest/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 21600"` \
      && curl -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/spot/instance-action
  ```

  Example response: `{"action": "terminate", "time": "2017-09-18T08:22:00Z"}` (or `"stop"`). When no interruption is pending, the item is absent and the request returns HTTP 404. — [AWS: Spot Instance interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)
- `[DOC]` `spot/termination-time` is "maintained for backward compatibility; you should use `instance-action` instead." The notice is also emitted as an EventBridge event, "EC2 Spot Instance Interruption Warning". — [AWS: Spot Instance interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html)

RunPod

- `[FORUM]` RunPod's blog states that spot instances can be interrupted without notice, while on-demand instances are non-interruptible. Seen in a search result summary; the article was not opened. — [RunPod blog: Spot vs. On-Demand](https://www.runpod.io/blog/spot-vs-on-demand-instances-runpod)
- `[UNVERIFIED]` A community thread says an interrupted pod receives SIGTERM and then SIGKILL after 5 seconds. Seen only in a search summary; the page returned HTTP 429 when fetched, so the author's role and date are unknown. — [answeroverflow thread](https://answeroverflow.com/m/1262811070603464704)
- `[UNVERIFIED]` RunPod's pod lifecycle docs list exit code 143 as "container received SIGTERM", and RunPod does not expose the stop reason through the API or console. Search summary only. — [RunPod: pod lifecycle](https://docs.runpod.io/pods/pod-lifecycle)
- `[UNVERIFIED]` RunPod's maintenance page warns that data stored only on container storage is lost when a pod is interrupted, restarted, stopped or terminated. Search summary only. — [RunPod: maintenance and outages](https://docs.runpod.io/pods/maintenance-and-outages)
- `[DOC]` RunPod storage persistence and prices: container disk $0.10/GB/month while running, "Temporary; erased when Pod stops"; volume disk $0.10/GB/month running and $0.20/GB/month stopped, "Persistent; retained until Pod deleted"; network volume $0.07/GB/month under 1 TB ($0.05 over 1 TB), "Permanent; portable between Pods". — [RunPod: pricing](https://docs.runpod.io/pods/pricing)
- `[DOC]` If the account balance reaches zero, "Pods without a network volume are terminated and their data cannot be recovered"; pods with a network volume are stopped and data is kept. — [RunPod: pricing](https://docs.runpod.io/pods/pricing)

Object storage prices

- `[DOC]` Cloudflare R2 Standard: $0.0185 per GB-month ($0.015 until 15 March 2027 for pay-as-you-go subscriptions started before 1 January 2027); Class A operations $4.50 per million; Class B $0.36 per million; egress free; free tier 10 GB-month, 1 million Class A, 10 million Class B. — [Cloudflare R2 pricing](https://developers.cloudflare.com/r2/pricing/)
- `[DOC]` Backblaze B2: $6.95 per TB per month; free egress up to 3x average monthly stored data, then $0.01 per GB; first 10 GB free. — [Backblaze B2 pricing](https://www.backblaze.com/cloud-storage/pricing)
- `[DOC]` AWS: the first 100 GB per month of data transfer out to the internet is free, aggregated across services. The S3 Standard per-GB storage rate was not present in the page content retrieved. — [AWS S3 pricing](https://aws.amazon.com/s3/pricing/)

### Inferences

- `[INFER]` Monthly cost of keeping one checkpoint, derived from the prices above:

  | Store | 6.2 GB (weights only) | 18.5 GB (full, stock AdamW) | 31 GB (full, float32 state) |
  |---|---|---|---|
  | RunPod network volume, $0.07/GB | $0.43 | $1.30 | $2.17 |
  | RunPod volume disk, running $0.10 / stopped $0.20 | $0.62 / $1.24 | $1.85 / $3.70 | $3.10 / $6.20 |
  | Cloudflare R2, $0.0185/GB, before free 10 GB | $0.11 | $0.34 | $0.57 |
  | Backblaze B2, $6.95/TB, before free 10 GB | $0.04 | $0.13 | $0.22 |

  Storage cost is small next to GPU time at these sizes. Upload time and egress terms matter more than the per-GB rate.
- `[INFER]` A ThinkForge step is a 256-trajectory rollout of up to 1024 tokens plus the policy update, which is likely minutes, not seconds (not measured). So:
  - On RunPod, a 5-second window, if it exists at all, cannot finish a step or write 18 GB. Anything since the last periodic checkpoint is lost.
  - On AWS, two minutes may not cover "finish the current step, then write and upload". Treat the notice as a chance to stop cleanly, not as a guarantee of saving.
  - Therefore choose the checkpoint interval by acceptable lost work. With `ckpt_save_interval: 100` a preemption can lose up to 100 steps; a full-state `latest.pt` every 5-20 steps is more in line with spot usage, with the write time from section 5 as the cost.
- `[INFER]` Recommended pattern:
  1. Periodic atomic `latest.pt` on a persistent mount (RunPod network volume, or the volume disk at `/workspace`), never on the container disk.
  2. Optional off-machine copy of milestones to object storage in a background process, so an upload never blocks training and a deleted pod does not take the only copy with it.
  3. SIGTERM handler that only sets a flag. The loop checks the flag at the step boundary, saves if the newest checkpoint is stale, and exits with a distinct code. Do not call `torch.save` from inside the handler: the signal can arrive in the middle of a CUDA call or of another save.

     ```python
     stop_requested = False
     def _on_sigterm(signum, frame):
         global stop_requested
         stop_requested = True
     signal.signal(signal.SIGTERM, _on_sigterm)
     # in the loop, after the step's checkpoint logic:
     if stop_requested:
         save_checkpoint_atomic(state, latest_path)
         sys.exit(0)
     ```

  4. On AWS, a small background thread polling `spot/instance-action` every 5 seconds that sets the same flag on a 200 response.
  5. Auto-resume entry point: on start, if `latest.pt` exists, load it and continue; otherwise start fresh. Wrap with a restart loop or set it as the container start command, for example `until python train.py --config config.yaml --resume auto; do sleep 10; done`, with a guard so a deterministic crash does not loop forever.
  6. On resume, log the saved versus current torch version, GPU name and config hash, and warn when they differ (section 4: exactness is not expected across hardware).
- `[INFER]` Reuse the original TensorBoard run directory on resume (store its name in the checkpoint), otherwise each restart produces a separate run. `[UNVERIFIED]` `SummaryWriter(purge_step=...)` can drop events logged after the checkpoint step.
- `[INFER]` Python signal handlers run between bytecodes in the main thread, so a SIGTERM that arrives during a long CUDA call is handled only when that call returns. With a short grace period the process may be killed before the handler ever runs.

### Gaps

- No official RunPod documentation was found that states the notice period or signal sequence for interruptible pods. The 5-second SIGTERM-then-SIGKILL figure is unconfirmed; the practical way to settle it is a test on a cheap spot pod or a question to RunPod support.
- Community Cloud versus Secure Cloud differences (availability of spot, host reliability, network volume support) were not found in the pages retrieved. Whether network volumes can be attached to Community Cloud pods is unverified and matters for this plan.
- Whether an interrupted RunPod spot pod restarts automatically and re-runs its start command was not established. One search summary also said spot pods are not available in RunPod's v2 API; not confirmed.
- S3 Standard storage price was not retrieved from a primary page (commonly quoted as $0.023/GB-month in us-east-1, `[UNVERIFIED]`).
- Hugging Face Hub as a checkpoint store (limits, private-repo storage quotas, upload speed for 6-20 GB files) was not researched.
- AWS EC2 rebalance recommendations (an earlier, weaker signal than the two-minute notice) were not covered.

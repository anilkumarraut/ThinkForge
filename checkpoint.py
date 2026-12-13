"""Saving and resuming training (new in ThinkForge).

Saving only the model weights is not enough to continue a stopped run.
A resume checkpoint here holds everything the next step depends on:

  - the model weights (only the trainable ones when LoRA is used)
  - the optimizer state (AdamW's running averages for every weight)
  - the step number, which also fixes the position in the shuffled data
  - the random number state, because answers are sampled randomly
"""

import os
from pathlib import Path

import torch


def atomic_save(obj, path) -> None:
    """Save to a temporary file, then rename it over the real one.

    If the machine dies in the middle of a save, the previous file is still
    complete. Without this, a crash could leave a half-written checkpoint.
    """
    path = Path(path)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def model_state(model) -> dict:
    """The weights worth saving.

    With full fine-tuning that is every weight. With LoRA the base model is
    frozen and never changes, so only the small adapter weights are saved.
    """
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    all_names = {name for name, _ in model.named_parameters()}
    state = model.state_dict()
    if trainable == all_names:
        return state
    return {name: value for name, value in state.items() if name in trainable}


def load_model_state(model, state: dict) -> None:
    """Load weights saved by model_state() and check nothing is missing."""
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"checkpoint has unknown weights: {result.unexpected_keys[:5]}")
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    missing_trainable = [name for name in result.missing_keys if name in trainable]
    if missing_trainable:
        raise ValueError(f"checkpoint lacks trainable weights: {missing_trainable[:5]}")


def load_weights_file(model, path) -> None:
    """Load weights from either a weights file or a full resume checkpoint."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    state = data["model"] if "model" in data and "optimizer" in data else data
    load_model_state(model, state)


def save_checkpoint(path, model, optimizer, step: int, extra: dict = None) -> None:
    """Save everything needed to continue training after `step`."""
    checkpoint = {
        "model": model_state(model),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "torch_rng": torch.get_rng_state(),
        "extra": extra or {},
    }
    # Answers are sampled on the GPU, so its random state matters most.
    if torch.cuda.is_available():
        checkpoint["cuda_rng"] = torch.cuda.get_rng_state_all()
    atomic_save(checkpoint, path)


def load_checkpoint(path, model, optimizer) -> dict:
    """Restore a checkpoint in place. Returns {"step": ..., "extra": ...}."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    load_model_state(model, checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["torch_rng"])
    if "cuda_rng" in checkpoint and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return {"step": checkpoint["step"], "extra": checkpoint["extra"]}

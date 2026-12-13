"""Start-up steps shared by train.py and evaluate.py (new in ThinkForge)."""

from pathlib import Path

import torch
import yaml

from lora import apply_lora
from qwen2_model import Transformer
from tokenizer import Tokenizer

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_model(config: dict):
    """Load the pretrained model and tokenizer described by the config.

    Returns (model, tokenizer, device, dtype). Also sets the default device
    and the random seed, so a run is repeatable from its config.
    """
    pretrained_model_path = Path(config["model"]["pretrained_model_path"])
    device = torch.device(config["model"]["device"])
    dtype = DTYPES.get(config["model"]["dtype"], torch.bfloat16)
    torch.set_default_device(device)
    torch.random.manual_seed(config["training"]["random_seed"])

    tokenizer = Tokenizer(str(pretrained_model_path / "tokenizer.json"))
    model = Transformer.from_pretrained(pretrained_model_path, device=device)

    # With LoRA the pretrained weights are frozen and only small adapters train.
    lora_config = config.get("lora", {})
    if lora_config.get("enabled", False):
        num_trainable = apply_lora(
            model, rank=lora_config["rank"], alpha=lora_config["alpha"]
        )
        print(f"LoRA enabled: {num_trainable:,} trainable parameters")

    return model, tokenizer, device, dtype

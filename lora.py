"""LoRA adapters written by hand (new in ThinkForge).

Full fine-tuning changes every weight of the model. LoRA freezes the model and
adds two small matrices, A and B, next to each linear layer:

    output = frozen_layer(x) + (alpha / rank) * B(A(x))

Only A and B are trained. For Qwen2.5-3B at rank 16 that is about 30 million
numbers instead of 3 billion, so the optimizer needs far less memory and a
checkpoint is about 120 MB instead of 6 GB.

B starts at zero, so at the start the model behaves exactly like the original.
A and B are kept in float32 even when the frozen model is bfloat16, so small
optimizer updates are not rounded away.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

# The seven linear layers inside every transformer block.
ATTENTION_LAYERS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_LAYERS = ("gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        device = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features, dtype=torch.float32, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, dtype=torch.float32, device=device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        update = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return out + (update * self.scaling).to(out.dtype)


def apply_lora(model, rank: int = 16, alpha: float = 32.0) -> int:
    """Freeze the model and wrap every linear layer in its blocks with LoRA.

    Call this after the pretrained weights are loaded. Returns the number of
    trainable parameters.
    """
    for param in model.parameters():
        param.requires_grad_(False)

    for block in model.layers:
        for name in ATTENTION_LAYERS:
            setattr(block.self_attn, name, LoRALinear(getattr(block.self_attn, name), rank, alpha))
        for name in MLP_LAYERS:
            setattr(block.mlp, name, LoRALinear(getattr(block.mlp, name), rank, alpha))

    return count_trainable_parameters(model)


def count_trainable_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

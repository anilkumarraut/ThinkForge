"""Tests for checkpoint resume and LoRA, using a tiny random model on the CPU.

Needs torch: `python tests/test_training.py`. No GPU, dataset or pretrained
model is required. The tiny model has the same code path as the real one.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from checkpoint import load_checkpoint, model_state, save_checkpoint
from data_types import MiniBatch
from lora import LoRALinear, apply_lora, count_trainable_parameters
from optimizer import MemoryEfficientAdamW
from qwen2_model import Qwen2Config, Transformer
from thinkForge import normalize_rewards_per_group, rollout, update_policy

DEVICE = torch.device("cpu")
DTYPE = torch.bfloat16
RANK = 4


class FakeTokenizer:
    eos_token = "<eos>"
    eos_token_id = 1
    pad_token_id = 0

    def detokenize(self, token_ids):
        return " ".join(str(t) for t in token_ids)


def fake_reward(response, numbers, target, end_token):
    """Reward answers for containing even tokens, so answers get different scores."""
    tokens = [int(t) for t in response.split()]
    reward = sum(t % 2 == 0 for t in tokens) / max(len(tokens), 1)
    return {"reward": reward, "reward_info": {"format_reward": 0.0, "answer_reward": 0.0}}


def tiny_config():
    return Qwen2Config(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_key_value_heads=2,
        vocab_size=64,
    )


def tiny_model():
    model = Transformer(tiny_config(), DEVICE)
    # Randomly initialised embeddings are large, which makes the model repeat
    # its last token almost every time. Shrinking them makes sampling properly
    # random, so the tests really depend on the random state.
    with torch.no_grad():
        model.embed_tokens.weight.mul_(0.1)
    return model


def build(mode: str, init_seed: int):
    """Build a tiny model and optimizer. `init_seed` sets the weights that a
    checkpoint is expected to overwrite."""
    if mode == "lora":
        torch.manual_seed(0)  # the frozen "pretrained" weights are always the same
        model = tiny_model().to(torch.bfloat16)
        torch.manual_seed(init_seed)
        apply_lora(model, rank=RANK, alpha=8)
    else:
        torch.manual_seed(init_seed)
        model = tiny_model()
        if mode == "offloaded":
            model = model.to(torch.bfloat16)
    model.train()
    optimizer = MemoryEfficientAdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-2,
        weight_decay=0.0,
        betas=(0.9, 0.999),
        enabled=(mode == "offloaded"),
        pin_memory=False,
    )
    return model, optimizer


def make_batch(step: int) -> MiniBatch:
    generator = torch.Generator().manual_seed(1000 + step)
    prefix_token_ids = [
        torch.randint(2, 64, (length,), generator=generator).tolist() for length in (4, 5, 6)
    ]
    return MiniBatch(
        prefix=[f"step {step} question {i}" for i in range(3)],
        prefix_tokens=[[] for _ in range(3)],
        prefix_token_ids=prefix_token_ids,
        numbers=[[1, 2, 3]] * 3,
        target=[6] * 3,
    )


def run_steps(model, optimizer, steps):
    """Run training steps and return every token the model generated."""
    generated = []
    for step in steps:
        episodes = rollout(
            model=model,
            tokenizer=FakeTokenizer(),
            batch=make_batch(step),
            max_gen_len=8,
            num_answer_per_question=4,
            reward_function=fake_reward,
            device=DEVICE,
            dtype=DTYPE,
        )
        generated.append([episode.generated_token_ids for episode in episodes])
        update_policy(
            model=model,
            optimizer=optimizer,
            episodes=episodes,
            micro_batch_size=2,
            pad_token_id=FakeTokenizer.pad_token_id,
            max_grad_norm=1.0,
            device=DEVICE,
            dtype=DTYPE,
        )
    return generated


def optimizer_tensors(optimizer):
    tensors = []
    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state[param]
            tensors.append((state["exp_avg"], state["exp_avg_sq"], float(state["step"])))
    return tensors


def check_resume(mode: str):
    # Run A: four steps without stopping.
    model_a, optimizer_a = build(mode, init_seed=11)
    torch.manual_seed(7)
    tokens_a = run_steps(model_a, optimizer_a, range(1, 5))

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "resume.pt"

        # Run B: two steps, save, then a brand new model and optimizer load
        # the checkpoint and do the last two steps.
        model_b, optimizer_b = build(mode, init_seed=11)
        torch.manual_seed(7)
        tokens_b = run_steps(model_b, optimizer_b, range(1, 3))
        save_checkpoint(path, model_b, optimizer_b, step=2, extra={"note": "test"})
        assert not path.with_name(path.name + ".tmp").exists()

        model_c, optimizer_c = build(mode, init_seed=99)  # different weights
        torch.manual_seed(555)  # different random state
        restored = load_checkpoint(path, model_c, optimizer_c)
        assert restored == {"step": 2, "extra": {"note": "test"}}
        tokens_b += run_steps(model_c, optimizer_c, range(3, 5))

        # Control: if the random state is not restored, the run must differ.
        # This shows the comparison below is able to fail.
        model_d, optimizer_d = build(mode, init_seed=99)
        load_checkpoint(path, model_d, optimizer_d)
        torch.manual_seed(555)
        tokens_d = run_steps(model_d, optimizer_d, range(3, 5))

    assert tokens_a == tokens_b, f"{mode}: resumed run generated different tokens"
    assert tokens_a[2:] != tokens_d, f"{mode}: control run should differ"

    state_a, state_c = model_state(model_a), model_state(model_c)
    assert state_a.keys() == state_c.keys()
    for name in state_a:
        assert torch.equal(state_a[name], state_c[name]), f"{mode}: weight {name} differs"

    for (m_a, v_a, step_a), (m_c, v_c, step_c) in zip(
        optimizer_tensors(optimizer_a), optimizer_tensors(optimizer_c)
    ):
        assert step_a == step_c == 4
        assert m_a.dtype == m_c.dtype and m_a.device == m_c.device
        assert torch.equal(m_a, m_c) and torch.equal(v_a, v_c), f"{mode}: optimizer state differs"


def test_resume_full_fine_tuning():
    check_resume("full")


def test_resume_with_cpu_offloaded_optimizer():
    check_resume("offloaded")


def test_resume_with_lora():
    check_resume("lora")


def test_offloaded_optimizer_state_stays_float32_on_cpu():
    model, optimizer = build("offloaded", init_seed=1)
    torch.manual_seed(7)
    run_steps(model, optimizer, range(1, 2))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "resume.pt"
        save_checkpoint(path, model, optimizer, step=1)
        model_2, optimizer_2 = build("offloaded", init_seed=2)
        load_checkpoint(path, model_2, optimizer_2)
    for param in optimizer_2.param_groups[0]["params"]:
        state = optimizer_2.state[param]
        assert param.dtype == torch.bfloat16
        assert state["exp_avg"].dtype == torch.float32
        assert state["exp_avg"].device.type == "cpu"
        assert type(state["step"]) is int


def test_lora_starts_identical_to_base_model():
    torch.manual_seed(0)
    model = Transformer(tiny_config(), DEVICE)
    tokens = torch.randint(2, 64, (2, 7))
    before = model(tokens)
    apply_lora(model, rank=RANK, alpha=8)
    after = model(tokens)
    assert torch.equal(before, after), "B starts at zero, so nothing should change"


def test_lora_trains_only_adapters():
    torch.manual_seed(0)
    model = Transformer(tiny_config(), DEVICE)
    num_trainable = apply_lora(model, rank=RANK, alpha=8)

    # Each wrapped layer adds rank * (inputs + outputs) weights.
    # Per block: q 32+32, k 32+16, v 32+16, o 32+32, and three MLP layers of 32+64.
    per_block = (64 + 48 + 48 + 64) + 3 * 96
    assert num_trainable == RANK * per_block * 2 == count_trainable_parameters(model)

    for name, param in model.named_parameters():
        assert param.requires_grad == ("lora_" in name), name

    model(torch.randint(2, 64, (2, 7))).sum().backward()
    for name, param in model.named_parameters():
        if "lora_B" in name:
            assert param.grad is not None and param.grad.abs().sum() > 0, name
        elif "lora_" not in name:
            assert param.grad is None, name

    assert all("lora_" in name for name in model_state(model)), "only adapters are saved"
    wrapped = sum(isinstance(m, LoRALinear) for m in model.modules())
    assert wrapped == 7 * 2


def test_lora_formula_for_qwen25_3b():
    # hidden 2048, key/value width 256, MLP width 11008, 36 blocks
    per_block = (2048 + 2048) + 2 * (2048 + 256) + (2048 + 2048) + 3 * (2048 + 11008)
    assert per_block * 36 == 1_870_848


def generate(model, tokenizer, greedy=True, **options):
    return rollout(
        model=model,
        tokenizer=tokenizer,
        batch=make_batch(1),
        max_gen_len=24,
        num_answer_per_question=4,
        reward_function=fake_reward,
        device=DEVICE,
        dtype=DTYPE,
        greedy=greedy,
        **options,
    )


def tokenizers_with_end_tokens(model):
    """Tokenizers whose end token makes exactly one of the three questions
    finish early: one tokenizer per question that allows it. Between them
    they remove rows from the front, middle and back of the batch."""

    class NoEndToken(FakeTokenizer):
        eos_token_id = None

    episodes = generate(model, NoEndToken(), compact=False)
    answers = [episodes[i].generated_token_ids for i in (0, 4, 8)]  # one per question
    tokenizers = []
    for question, answer in enumerate(answers):
        others = set().union(*(a for i, a in enumerate(answers) if i != question))
        only_here = [t for t in answer if t not in others and t != FakeTokenizer.pad_token_id]
        if only_here:

            class WithEndToken(FakeTokenizer):
                eos_token_id = only_here[-1]  # the latest such token

            tokenizers.append(WithEndToken())
    assert len(tokenizers) >= 2, "tiny model is too repetitive; change the seed"
    return tokenizers


def test_dropping_finished_answers_gives_identical_output():
    torch.manual_seed(5)
    model = tiny_model()

    calls = []
    original = model.compact_kv_cache
    model.compact_kv_cache = lambda keep, length: (calls.append(len(keep)), original(keep, length))

    for tokenizer in tokenizers_with_end_tokens(model):

        def result(**options):
            episodes = generate(model, tokenizer, **options)
            return [(e.generated_token_ids, e.is_finished) for e in episodes]

        calls.clear()
        reference = result(compact=False)
        assert not calls
        assert sum(finished for _, finished in reference) == 4, "one question finishes"
        assert len({len(ids) for ids, _ in reference}) > 1, "answers differ in length"

        # Drop finished answers as soon as any finish, and at the default setting.
        assert result(compact=True, compact_threshold=1.0) == reference
        assert calls == [8], "the cache should be compacted once, to 8 rows"
        assert result(compact=True) == reference


def test_sampling_with_dropped_answers_is_well_formed():
    torch.manual_seed(5)
    model = tiny_model()
    tokenizer = tokenizers_with_end_tokens(model)[0]
    torch.manual_seed(5)
    episodes = generate(model, tokenizer, greedy=False, compact=True, compact_threshold=1.0)
    assert len(episodes) == 12
    for episode in episodes:
        ids = episode.generated_token_ids
        if episode.is_finished:
            assert ids[-1] == tokenizer.eos_token_id and ids.count(tokenizer.eos_token_id) == 1
        else:
            assert tokenizer.eos_token_id not in ids


def test_std_normalization_switch():
    from data_types import Episode

    def episode(reward):
        return Episode("q", "q", [2], [], [3], True, reward, {})

    episodes = [episode(0.0), episode(1.0)]
    with_std = [e.reward for e in normalize_rewards_per_group(episodes, use_std=True)]
    without = [e.reward for e in normalize_rewards_per_group(episodes, use_std=False)]
    assert without == [-0.5, 0.5]
    assert abs(with_std[1] - 0.5 / (0.5 + 1e-4)) < 1e-9


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"\rok  {name}" + " " * 60)
    print("ALL PASSED")

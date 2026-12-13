# Modified from GRPO-Zero (https://github.com/policy-gradient/GRPO-Zero), Apache-2.0.
# Changes: imports the renamed thinkForge module; optional max_steps limit;
# --resume to continue a stopped run; resumable data order; optional LoRA;
# evaluation moved to evaluation.py; option to switch off std normalization.
import html
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard.writer import SummaryWriter

from checkpoint import atomic_save, load_checkpoint, model_state, save_checkpoint
from cloud import download_from_s3, spot_interruption_pending, upload_to_s3
from countdown_task import CountdownTasksDataset, ResumableSampler, reward_function
from evaluation import evaluate
from optimizer import MemoryEfficientAdamW
from runtime import build_model, load_config
from thinkForge import rollout, update_policy

RESUME_FILE_NAME = "resume_latest.pt"


def main(config_path: str, resume: bool = False):
    config = load_config(config_path)
    model, tokenizer, device, dtype = build_model(config)
    model.train()
    BATCH_SIZE = config["training"]["batch_size"]
    NUM_QUESTIONS_PER_BATCH = config["training"]["num_questions_per_batch"]
    NUM_ANSWERS_PER_QUESTION = BATCH_SIZE // NUM_QUESTIONS_PER_BATCH

    train_dataset = CountdownTasksDataset(
        data_path=config["data"]["path"],
        tokenizer=tokenizer,
        split="train",
        test_size=config["data"]["test_size"],
        split_method=config["data"].get("split_method", "hashed"),
    )

    optimizer = MemoryEfficientAdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        betas=config["training"]["betas"],
        enabled=config["training"]["memory_efficient_adamw"],
    )

    ckpt_dir = Path(config["training"]["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_file = ckpt_dir / RESUME_FILE_NAME
    # Stop after this many steps. If unset, train on the whole dataset once.
    max_steps = config["training"].get("max_steps")

    # Optional AWS settings: where to back up checkpoints, and whether to
    # watch for a Spot interruption warning.
    cloud_config = config.get("cloud", {})
    s3_uri = cloud_config.get("s3_uri")
    watch_spot = cloud_config.get("watch_spot_interruption", False)

    # On a new machine the resume file is not on disk yet, so fetch the backup.
    if resume and not resume_file.exists() and s3_uri:
        if download_from_s3(resume_file, s3_uri):
            print(f"Downloaded {resume_file.name} from {s3_uri}")

    # Continue a stopped run: restore the weights, optimizer and random state,
    # and find out how many steps were already done.
    start_step = 0
    current_time = datetime.now().strftime(r"%Y%m%d-%H%M%S")
    log_dir = f"{config['training']['log_dir']}/{current_time}"
    if resume and resume_file.exists():
        restored = load_checkpoint(resume_file, model, optimizer)
        start_step = restored["step"]
        log_dir = restored["extra"].get("log_dir", log_dir)
        print(f"Resumed from {resume_file} at step {start_step}")
    elif resume:
        print(f"No resume file at {resume_file}, starting from step 0")
    tb_writer = SummaryWriter(log_dir=log_dir)

    # The shuffle order depends only on the seed, so a resumed run skips the
    # questions it has already used and carries on with the same order.
    train_dataloader = DataLoader(
        train_dataset,
        sampler=ResumableSampler(
            len(train_dataset),
            seed=config["training"]["random_seed"],
            start_index=start_step * NUM_QUESTIONS_PER_BATCH,
        ),
        collate_fn=CountdownTasksDataset.collate_fn,
        generator=torch.Generator(device=device),
        batch_size=NUM_QUESTIONS_PER_BATCH,
    )

    if max_steps is not None and start_step >= max_steps:
        print(f"Already at step {start_step} (max_steps is {max_steps}), nothing to do.")
        tb_writer.close()
        return

    start_time = time.time()
    for step, batch in enumerate(train_dataloader, start=start_step + 1):
        episodes = rollout(
            model=model,
            tokenizer=tokenizer,
            batch=batch,
            max_gen_len=config["training"]["max_gen_len"],
            num_answer_per_question=NUM_ANSWERS_PER_QUESTION,
            reward_function=reward_function,
            device=device,
            dtype=dtype,
        )
        if config["training"]["skip_unfinished_episodes"]:
            episodes = [episode for episode in episodes if episode.is_finished]
        results = update_policy(
            model=model,
            optimizer=optimizer,
            episodes=episodes,
            micro_batch_size=config["training"]["micro_batch_size"],
            pad_token_id=tokenizer.pad_token_id,
            max_grad_norm=config["training"]["max_grad_norm"],
            device=device,
            dtype=dtype,
            use_std=config["training"].get("advantage_std_normalization", True),
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        end_time = time.time()
        duration = end_time - start_time
        start_time = end_time

        # compute and log important metrics
        reward = [episode.reward for episode in episodes]
        formatted_reward = [
            episode.reward_info["format_reward"] for episode in episodes
        ]
        answer_reward = [episode.reward_info["answer_reward"] for episode in episodes]
        num_finished_episodes = sum(episode.is_finished for episode in episodes)
        mean_reward = np.mean(reward)
        std_reward = np.std(reward)
        success_rate = np.mean(answer_reward)
        format_reward = np.mean(formatted_reward)
        grad_norm = results["grad_norm"]
        entropy = results["entropy"]
        lr = optimizer.param_groups[0]["lr"]
        loss = results["loss"]
        mean_response_len = np.mean(
            [len(episode.generated_token_ids) for episode in episodes]
        )
        print(
            f"\rStep {step}, mean_reward: {mean_reward:.2f}, "
            f"train success_rate: {success_rate:.2f}, "
            f"grad_norm: {grad_norm:.2f}, duration: {duration:.2f}, "
            f"num_finished_episodes: {num_finished_episodes}, "
            f"mean_response_len: {mean_response_len:.2f}, "
            f"entropy: {entropy:.2f}"
        )
        if step % config["training"]["eval_interval"] == 0:
            # A quick check on part of the test set. Use evaluate.py for the
            # full test set.
            eval_results = evaluate(
                model,
                tokenizer,
                device,
                dtype,
                config,
                max_examples=config["training"].get("eval_size", 128),
            )
            eval_success_rate = eval_results["accuracy"]
            print(f"\rEval success rate: {eval_success_rate:.2f}" + " " * 100)
            tb_writer.add_scalar("success_rate/eval", eval_success_rate, step)

        tb_writer.add_scalar("loss", loss, step)
        tb_writer.add_scalar("mean_reward", mean_reward, step)
        tb_writer.add_scalar("std_reward", std_reward, step)
        tb_writer.add_scalar("success_rate/train", success_rate, step)
        tb_writer.add_scalar("format_reward", format_reward, step)
        tb_writer.add_scalar("grad_norm", grad_norm, step)
        tb_writer.add_scalar("duration", duration, step)
        tb_writer.add_scalar("num_finished_episodes", num_finished_episodes, step)
        tb_writer.add_scalar("learning_rate", lr, step)
        tb_writer.add_scalar("mean_response_len", mean_response_len, step)
        tb_writer.add_scalar("entropy", entropy, step)
        for i, episode in enumerate(episodes):
            # TensorBoard treats text as markdown.
            text = html.escape(episode.text)
            tb_writer.add_text(f"text_{i}", f"<pre>{text}</pre>", step)

        is_last_step = max_steps is not None and step >= max_steps
        # AWS is about to take this Spot instance back: save and stop.
        is_interrupted = watch_spot and spot_interruption_pending()

        # save the weights at regular intervals
        if step % config["training"]["ckpt_save_interval"] == 0 or is_last_step:
            output_file = ckpt_dir / f"ckpt_{step:06d}.pt"
            atomic_save(model_state(model), output_file)
            print(f"Saved checkpoint to {output_file}")
            upload_to_s3(output_file, s3_uri)

        # save everything needed to continue this run (overwritten each time)
        resume_interval = config["training"].get(
            "resume_save_interval", config["training"]["ckpt_save_interval"]
        )
        if step % resume_interval == 0 or is_last_step or is_interrupted:
            save_checkpoint(
                resume_file, model, optimizer, step, extra={"log_dir": log_dir}
            )
            print(f"Saved resume state to {resume_file}")
            upload_to_s3(resume_file, s3_uri)

        if is_interrupted:
            print(f"Spot interruption warning received at step {step}, stopping.")
            break

        if is_last_step:
            print(f"Reached max_steps ({max_steps}), stopping.")
            break

    tb_writer.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from the resume file in ckpt_dir if there is one",
    )
    args = parser.parse_args()
    main(args.config, resume=args.resume)

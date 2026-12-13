"""Score a model on the full held-out test set (new in ThinkForge).

Examples:
    # the untrained model (the baseline)
    uv run evaluate.py

    # a trained checkpoint
    uv run evaluate.py --ckpt ckpt/ckpt_000300.pt --output results/step300.json
"""

import json
from argparse import ArgumentParser
from pathlib import Path

from checkpoint import load_weights_file
from evaluation import evaluate
from runtime import build_model, load_config


def main():
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--ckpt", type=str, default=None, help="omit to score the untrained model")
    parser.add_argument("--max-examples", type=int, default=None, help="score only the first N test problems")
    parser.add_argument("--sample", action="store_true", help="sample answers instead of greedy decoding")
    parser.add_argument("--output", type=str, default=None, help="write the results to this JSON file")
    args = parser.parse_args()

    config = load_config(args.config)
    model, tokenizer, device, dtype = build_model(config)
    if args.ckpt is not None:
        load_weights_file(model, args.ckpt)

    results = evaluate(
        model,
        tokenizer,
        device,
        dtype,
        config,
        max_examples=args.max_examples,
        greedy=not args.sample,
    )
    results["checkpoint"] = args.ckpt or "untrained"
    results["config"] = args.config

    print("\r" + json.dumps(results, indent=2))
    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2))
        print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()

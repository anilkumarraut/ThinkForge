"""Turn evaluation results into a Markdown table (new in ThinkForge).

Each file written by `evaluate.py --output ...` becomes one row. If one of the
files is the untrained model, the other rows also show the change from it.

Example:
    uv run python make_results_table.py results/*.json --output results/table.md
"""

import json
from argparse import ArgumentParser
from pathlib import Path

HEADER = (
    "| Model | Problems | Accuracy (95% CI) | Change | 3 numbers | 4 numbers "
    "| Exact format | Valid reasoning steps |\n"
    "|---|---|---|---|---|---|---|---|"
)


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def build_row(result: dict, baseline: dict = None) -> str:
    low, high = result["accuracy_95ci"]
    by_size = result.get("accuracy_by_count_of_numbers", {})

    def size_accuracy(size: str) -> str:
        return percent(by_size[size]["accuracy"]) if size in by_size else "n/a"

    if baseline is None or result is baseline:
        change = "baseline" if result is baseline else "n/a"
    else:
        change = f"{100 * (result['accuracy'] - baseline['accuracy']):+.1f} points"

    reasoning = result.get("reasoning")
    valid_steps = percent(reasoning["valid_step_rate"]) if reasoning else "n/a"

    cells = [
        result.get("checkpoint", "unknown"),
        str(result["num_problems"]),
        f"{percent(result['accuracy'])} ({percent(low)} to {percent(high)})",
        change,
        size_accuracy("3"),
        size_accuracy("4"),
        percent(result["full_format_rate"]),
        valid_steps,
    ]
    return "| " + " | ".join(cells) + " |"


def build_table(results: list) -> str:
    """One row per result, the untrained model first."""
    baseline = next((r for r in results if r.get("checkpoint") == "untrained"), None)
    ordered = sorted(results, key=lambda r: (r is not baseline, r.get("checkpoint", "")))
    rows = [build_row(result, baseline) for result in ordered]
    return "\n".join([HEADER, *rows])


def main():
    parser = ArgumentParser()
    parser.add_argument("files", nargs="+", help="JSON files written by evaluate.py")
    parser.add_argument("--output", type=str, default=None, help="write the table to this file")
    args = parser.parse_args()

    results = [json.loads(Path(file).read_text()) for file in args.files]
    table = build_table(results)
    print(table)
    if args.output is not None:
        Path(args.output).write_text(table + "\n")


if __name__ == "__main__":
    main()

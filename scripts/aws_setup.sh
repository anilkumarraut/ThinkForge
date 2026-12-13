#!/usr/bin/env bash
# Prepare a fresh AWS GPU instance for ThinkForge.
#
# Tested layout: "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)"
# on g6e.xlarge (48GB GPU) or g6.4xlarge (24GB GPU), with a 150GB disk.
#
# Usage, from the ThinkForge folder on the instance:
#     bash scripts/aws_setup.sh
#
# It is safe to run again: steps that are already done are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "== Disk =="
df -h . | tail -n 1

echo "== Python environment =="
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv sync

echo "== Tools =="
sudo apt-get update -y
sudo apt-get install -y git-lfs tmux
git lfs install

echo "== Dataset and pretrained model =="
if [ ! -d Countdown-Tasks-3to4 ]; then
    git clone https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4
fi
if [ ! -d Qwen2.5-3B-Instruct ]; then
    git clone https://huggingface.co/Qwen/Qwen2.5-3B-Instruct
fi

echo "== Tests =="
uv run python tests/test_arithmetic.py | tail -n 1
uv run python tests/test_countdown.py | tail -n 1
uv run python tests/test_training.py 2>/dev/null | tail -n 1

echo
echo "Setup finished. Next:"
echo "    tmux                          # keeps training alive if you disconnect"
echo "    bash scripts/aws_run.sh       # or: bash scripts/aws_run.sh config_24GB.yaml"

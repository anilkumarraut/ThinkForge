#!/usr/bin/env bash
# Train on an AWS GPU instance, continuing from the last saved state.
#
# Usage, from the ThinkForge folder (inside tmux):
#     bash scripts/aws_run.sh                  # 48GB GPU, config.yaml
#     bash scripts/aws_run.sh config_24GB.yaml # 24GB GPU
#
# The script always passes --resume, so running it again after a stop, a
# crash or a Spot interruption continues the same run. If training crashes it
# is restarted, up to MAX_RESTARTS times.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

CONFIG="${1:-config.yaml}"
MAX_RESTARTS=5

attempt=0
while true; do
    uv run train.py --config "$CONFIG" --resume
    status=$?
    if [ "$status" -eq 0 ]; then
        echo "Training finished or stopped cleanly."
        break
    fi
    attempt=$((attempt + 1))
    if [ "$attempt" -ge "$MAX_RESTARTS" ]; then
        echo "Training failed $attempt times. Giving up; check the error above."
        exit "$status"
    fi
    echo "Training exited with status $status. Restarting in 30 seconds (attempt $attempt of $MAX_RESTARTS)."
    sleep 30
done

echo
echo "Remember to download your results and TERMINATE the instance to stop billing."

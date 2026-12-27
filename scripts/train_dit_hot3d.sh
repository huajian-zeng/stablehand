#!/usr/bin/env bash
set -euo pipefail
PYTHON=${PYTHON:-python}
RUN=${RUN:-dit_hot3d}
CONFIG=${CONFIG:-configs/train_dit_hot3d.json}
exec "$PYTHON" -m train.train_hand \
    --config "$CONFIG" --save_dir "outputs/train/$RUN" "$@"

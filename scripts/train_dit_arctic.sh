#!/usr/bin/env bash
set -euo pipefail
PYTHON=${PYTHON:-python}
RUN=${RUN:-dit_arctic}
CONFIG=${CONFIG:-configs/train_dit_arctic.json}
exec "$PYTHON" -m train.train_hand \
    --config "$CONFIG" --save_dir "outputs/train/$RUN" "$@"

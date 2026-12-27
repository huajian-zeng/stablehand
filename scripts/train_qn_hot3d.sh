#!/usr/bin/env bash
set -euo pipefail
PYTHON=${PYTHON:-python}
RUN=${RUN:-qn_hot3d}
CONFIG=${CONFIG:-configs/train_qn_hot3d.json}
exec "$PYTHON" -m train.train_hand \
    --config "$CONFIG" --save_dir "outputs/train/$RUN" "$@"

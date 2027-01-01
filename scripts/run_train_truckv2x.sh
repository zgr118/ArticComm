#!/usr/bin/env bash
set -euo pipefail

# Train ArticComm on TruckV2X Setting A (3-agent) & Setting B (4-agent)
PYTHON=${PYTHON:-python}
WORKERS=${WORKERS:-8}

$PYTHON opencood/tools/train_truckv2x.py \
    --hypes_yaml opencood/hypes_yaml/truckv2x/p2_articcomm_setting_a.yaml \
    --save_dir ./checkpoints/articcomm_setting_a \
    --num_workers "$WORKERS" --eval_freq 2 --val_max_frames 800

$PYTHON opencood/tools/train_truckv2x.py \
    --hypes_yaml opencood/hypes_yaml/truckv2x/p2_articcomm_setting_b.yaml \
    --save_dir ./checkpoints/articcomm_setting_b \
    --num_workers "$WORKERS" --eval_freq 2 --val_max_frames 800

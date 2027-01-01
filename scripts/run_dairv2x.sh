#!/usr/bin/env bash
set -euo pipefail

# Cross-dataset training & evaluation on real-world DAIR-V2X-C
PYTHON=${PYTHON:-python}
OUT_DIR=${OUT_DIR:-./results/dairv2x}
mkdir -p "$OUT_DIR"

for cfg in dair_attfuse dair_where2comm dair_articcomm; do
    $PYTHON opencood/tools/train_truckv2x.py \
        --hypes_yaml "opencood/hypes_yaml/dairv2x/${cfg}.yaml" \
        --save_dir "./checkpoints/${cfg}" \
        --num_workers 6 --eval_freq 2 --val_max_frames 600
done

$PYTHON opencood/tools/eval_truckv2x.py --model_dir ./checkpoints/dair_attfuse --output_json "$OUT_DIR/dair_attfuse_val.json"
$PYTHON opencood/tools/eval_truckv2x.py --model_dir ./checkpoints/dair_where2comm --comm_ratio 0.10 --output_json "$OUT_DIR/dair_where2comm_r10_val.json"
$PYTHON opencood/tools/eval_truckv2x.py --model_dir ./checkpoints/dair_articcomm --comm_ratio 0.20 --quant_bits 8 --output_json "$OUT_DIR/dair_articcomm_full_val.json"
$PYTHON opencood/tools/eval_truckv2x.py --model_dir ./checkpoints/dair_articcomm --comm_ratio 0.05 --quant_bits 8 --output_json "$OUT_DIR/dair_articcomm_lite_val.json"

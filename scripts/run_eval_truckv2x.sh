#!/usr/bin/env bash
set -euo pipefail

# Evaluate ArticComm-Full (r=0.20, INT8) & ArticComm-Lite (r=0.05, INT8) across all egos
PYTHON=${PYTHON:-python}
TEST_DIR=${TEST_DIR:-./data/TruckV2X/test}
MODEL_A=${MODEL_A:-./checkpoints/articcomm_setting_a}
MODEL_B=${MODEL_B:-./checkpoints/articcomm_setting_b}
OUT_DIR=${OUT_DIR:-./results/evals}
mkdir -p "$OUT_DIR"

for ego in truck cav roadside; do
    $PYTHON opencood/tools/eval_truckv2x.py \
        --model_dir "$MODEL_A" --eval_dir "$TEST_DIR" \
        --setting setting_a --ego_agent "$ego" \
        --comm_ratio 0.20 --quant_bits 8 \
        --output_json "$OUT_DIR/setting_a_${ego}_full_r20_int8.json"

    $PYTHON opencood/tools/eval_truckv2x.py \
        --model_dir "$MODEL_A" --eval_dir "$TEST_DIR" \
        --setting setting_a --ego_agent "$ego" \
        --comm_ratio 0.05 --quant_bits 8 \
        --output_json "$OUT_DIR/setting_a_${ego}_lite_r05_int8.json"
done

for setting in setting_b setting_b_2agent; do
    $PYTHON opencood/tools/eval_truckv2x.py \
        --model_dir "$MODEL_B" --eval_dir "$TEST_DIR" \
        --setting "$setting" --ego_agent tractor \
        --comm_ratio 0.20 --quant_bits 8 \
        --output_json "$OUT_DIR/${setting}_tractor_full_r20_int8.json"
done

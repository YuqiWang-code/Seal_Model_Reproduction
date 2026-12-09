#!/bin/bash
# B3 诊断：同一套融合权重下，把检测器框的置信度阈值降到 0.02 / 0.05 / 0.20，
# 在 Seal **val** 上比 8 项指标（500 张，只看趋势，不选测试集）。
set -u
R=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/cdrepro/bin/python
cd "$R/Ours/RS" || exit 1
export PYTHONPATH="$PWD/sam3"
export CUDA_VISIBLE_DEVICES=1

for CONF in 0.02 0.05 0.20; do
  TAG=$(echo "$CONF" | tr -d '.')
  SET="$R/prompt_free/val_lc$TAG"
  MAP="$R/prompt_free/val_lc${TAG}_maps"
  echo "==== conf $CONF -> $SET"
  "$PY" "$R/tools/build_prompt_boxes.py" \
    --labels "$R/rgbt_baselines/ICAFusion/runs/detect/icafusion_val_lc/labels" \
    --src "$R/Seal_data/val" --out "$SET" --conf "$CONF" 2>&1 | tail -2
  echo "  框数: $(cat "$SET"/box/*.txt 2>/dev/null | wc -l)  全图框: $(grep -l '^0 0 622 417$' "$SET"/box/*.txt 2>/dev/null | wc -l)"
  rm -rf "$MAP"
  "$PY" test.py --checkpoint "$R/Ours/CODE/train_logs2/best.pth" \
    --sam_checkpoint "$R/Ours/weights/sam3.pt" \
    --test_data_dir "$SET" --save_dir "$MAP" 2>&1 | tail -3
  echo "  预测图: $(ls "$MAP"/*.png 2>/dev/null | wc -l)"
done
echo B3_VAL_DONE

#!/bin/bash
# val 上的 GT 框参考：1105 权重直接跑 Seal_data/val（box 目录就是 GT 框），给出提示天花板。
set -u
R=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/cdrepro/bin/python
cd "$R/Ours/RS" || exit 1
export PYTHONPATH="$PWD/sam3"
export CUDA_VISIBLE_DEVICES=1
MAP="$R/prompt_free/val_gt_maps"
rm -rf "$MAP"
"$PY" test.py --checkpoint "$R/Ours/CODE/train_logs2/best.pth" \
  --sam_checkpoint "$R/Ours/weights/sam3.pt" \
  --test_data_dir "$R/Seal_data/val" --save_dir "$MAP" 2>&1 | tail -2
echo "  预测图: $(ls "$MAP"/*.png 2>/dev/null | wc -l)"
bash "$R/tools/eval_maps.sh" "$MAP" "$R/Seal_data/val/GT" "$R/prompt_free/eval/val_gt" 2>&1 | tail -1
echo VAL_GT_DONE

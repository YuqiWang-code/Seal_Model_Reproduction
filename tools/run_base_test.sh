#!/bin/bash
# 干净对照：1105 权重（未做提示扰动微调）在**干净**的检测器框提示集上跑 test，作为 B1 的 before。
set -u
R=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/cdrepro/bin/python
cd "$R/Ours/RS" || exit 1
export PYTHONPATH="$PWD/sam3"
export CUDA_VISIBLE_DEVICES=1
MAP="$R/prompt_free/test_maps_base"
rm -rf "$MAP"
"$PY" test.py --checkpoint "$R/Ours/CODE/train_logs2/best.pth" \
  --sam_checkpoint "$R/Ours/weights/sam3.pt" \
  --test_data_dir "$R/prompt_free/test" --save_dir "$MAP" 2>&1 | tail -2
echo "  预测图: $(ls "$MAP"/*.png 2>/dev/null | wc -l)"
bash "$R/tools/eval_maps.sh" "$MAP" "$R/Seal_data/test/GT" "$R/prompt_free/eval/test_base" 2>&1 | tail -1
echo BASE_TEST_DONE

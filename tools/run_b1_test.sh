#!/bin/bash
# 等 B1 训练结束，用 best.pth 在 Seal test 上跑一次推理并算 8 项指标。
set -u
R=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/cdrepro/bin/python
LOG="$R/prompt_free/logs/b1.log"
while ! grep -q "PF_B1_DONE" "$LOG" 2>/dev/null; do sleep 60; done
echo "B1 训练结束：$(grep -a 'bestIoU' "$LOG" | tail -1)"

cd "$R/Ours/RS" || exit 1
export PYTHONPATH="$PWD/sam3"
export CUDA_VISIBLE_DEVICES=1
MAP="$R/prompt_free/test_maps_b1"
rm -rf "$MAP"
echo "== test 推理"
"$PY" test.py --checkpoint "$R/Ours/RS/train_logs/pf_b1/best.pth" \
  --sam_checkpoint "$R/Ours/weights/sam3.pt" \
  --test_data_dir "$R/prompt_free/test" --save_dir "$MAP" 2>&1 | tail -2
echo "  预测图: $(ls "$MAP"/*.png 2>/dev/null | wc -l)"
echo "== test 指标"
bash "$R/tools/eval_maps.sh" "$MAP" "$R/Seal_data/test/GT" "$R/prompt_free/eval/test_b1" 2>&1 | tail -1
echo B1_TEST_DONE

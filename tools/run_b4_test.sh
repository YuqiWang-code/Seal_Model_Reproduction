#!/bin/bash
# 等 B4 训练结束，用 best.pth 在 Seal test 上跑一次推理并算 8 项指标。
set -u
R=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/cdrepro/bin/python
LOG="$R/prompt_free/logs/b4.log"
while ! grep -q "PF_B4_DONE" "$LOG" 2>/dev/null; do sleep 60; done
echo "B4 训练结束：$(grep -a 'bestIoU' "$R/Ours/RS/train_logs/pf_b4/train.log" | tail -1)"

cd "$R/Ours/RS" || exit 1
export PYTHONPATH="$PWD/sam3"
export CUDA_VISIBLE_DEVICES=1
MAP="$R/prompt_free/test_maps_b4"
rm -rf "$MAP"
echo "== test 推理"
"$PY" test.py --checkpoint "$R/Ours/RS/train_logs/pf_b4/best.pth" \
  --sam_checkpoint "$R/Ours/weights/sam3.pt" \
  --test_data_dir "$R/prompt_free/test" --save_dir "$MAP" 2>&1 | tail -2
echo "  预测图: $(ls "$MAP"/*.png 2>/dev/null | wc -l)"
echo "== test 指标"
bash "$R/tools/eval_maps.sh" "$MAP" "$R/Seal_data/test/GT" "$R/prompt_free/eval/test_b4" 2>&1 | tail -1
echo B4_TEST_DONE

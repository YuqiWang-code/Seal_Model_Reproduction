#!/bin/bash
# B1 正式运行：比例化提示扰动（位移 20% 框尺寸 + 1 px 绝对量、尺度 10%、丢 5%、假框 10%）。
# 验证集 = 检测器框影子集，即测试时的真实提示条件；best.pth 按该条件 val IoU 选。
set -u
R=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/cdrepro/bin/python
cd "$R/Ours/RS" || exit 1
export PYTHONPATH="$PWD/sam3"
export CUDA_VISIBLE_DEVICES=1
"$PY" -u train.py --epoch 8 --lr 5e-6 \
  --resume_ckpt "$R/Ours/CODE/train_logs2/best.pth" \
  --train_data_dir "$R/Seal_data/train" \
  --val_data_dir "$R/prompt_free/val_c0.20" \
  --save_path train_logs/pf_b1 \
  --checkpoint "$R/Ours/weights/sam3.pt" \
  --prompt-jitter 1.0 --prompt-drop 0.05 --prompt-extra 0.10 --prompt-size-frac 0.10 \
  --num_workers 4 --log_every 300
echo PF_B1_DONE

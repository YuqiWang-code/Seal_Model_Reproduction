#!/bin/bash
# B1 主线：从现有 Ours 检查点出发，用"扰动提示"继续训练 10 epoch。
# 验证集指向检测器框影子集（prompt_free/val_c0.20），即测试时的真实提示条件，
# 因此 best.pth 就是在"提示不完美"条件下 val IoU 最优的那个。
set -u
R=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/cdrepro/bin/python
cd "$R/Ours/RS" || exit 1
export PYTHONPATH="$PWD/sam3"
export CUDA_VISIBLE_DEVICES=1
"$PY" -u train.py \
  --epoch 10 --lr 2e-5 \
  --resume_ckpt "$R/Ours/CODE/train_logs2/best.pth" \
  --train_data_dir "$R/Seal_data/train" \
  --val_data_dir "$R/prompt_free/val_c0.20" \
  --save_path train_logs/pf_ft10 \
  --checkpoint "$R/Ours/weights/sam3.pt" \
  --prompt-jitter 6 --prompt-drop 0.15 --prompt-extra 0.5 \
  --num_workers 4 --log_every 200
echo PF_FT10_DONE

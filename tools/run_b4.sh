#!/bin/bash
# B4：B1 + 解冻 RGB/T 两路模态 LoRA（其余与 B1 完全相同：同一 1105 起点、同 lr、同扰动、同 val 影子集）。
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
  --save_path train_logs/pf_b4 \
  --checkpoint "$R/Ours/weights/sam3.pt" \
  --train-modality-lora \
  --prompt-jitter 1.0 --prompt-drop 0.05 --prompt-extra 0.10 --prompt-size-frac 0.10 \
  --num_workers 4 --log_every 300
echo PF_B4_DONE

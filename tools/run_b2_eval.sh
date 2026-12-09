#!/bin/bash
# B2 闭环：把 conf 0.20 的 val 检测器框精修后，走同一套 SAM3 推理与 8 项指标，与未精修对照。
set -u
R=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/cdrepro/bin/python
cd "$R/Ours/RS" || exit 1
export PYTHONPATH="$PWD/sam3"
export CUDA_VISIBLE_DEVICES=1

echo "== 精修 conf0.20 val 框"
"$PY" "$R/tools/b2_refine.py" --mode apply --split val --det_conf 0.20 \
  --labels "$R/rgbt_baselines/ICAFusion/runs/detect/icafusion_val_lc/labels" \
  --out "$R/prompt_free/b2/val_c020_box" --ckpt "$R/prompt_free/b2/best.pt" 2>&1 | tail -2

echo "== 组装影子集"
"$PY" "$R/tools/build_prompt_boxes.py" --labels "$R/prompt_free/b2/val_c020_box" \
  --src "$R/Seal_data/val" --out "$R/prompt_free/val_b2" --conf 0.20 2>&1 | tail -2
echo "  框数: $(cat "$R/prompt_free/val_b2"/box/*.txt 2>/dev/null | wc -l)"

echo "== SAM3 推理"
rm -rf "$R/prompt_free/val_b2_maps"
"$PY" test.py --checkpoint "$R/Ours/CODE/train_logs2/best.pth" \
  --sam_checkpoint "$R/Ours/weights/sam3.pt" \
  --test_data_dir "$R/prompt_free/val_b2" --save_dir "$R/prompt_free/val_b2_maps" 2>&1 | tail -2

echo "== 指标"
bash "$R/tools/eval_maps.sh" "$R/prompt_free/val_b2_maps" "$R/Seal_data/val/GT" "$R/prompt_free/eval/val_b2" 2>&1 | tail -1
echo B2_EVAL_DONE

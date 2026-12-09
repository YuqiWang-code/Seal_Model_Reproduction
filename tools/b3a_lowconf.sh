#!/bin/bash
# B3a：低阈值 + 宽 NMS 推理，量出检测器的召回上限，并产出 B2 的训练标签。
# 同时对 val 与 train 跑；train 的标签用于训练 B2 框精修头。
set -u
R=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/rgbt_yolo/bin/python
cd "$R/rgbt_baselines/ICAFusion" || exit 1
export CUDA_VISIBLE_DEVICES=1

W=runs/seal/icafusion_640/weights/best.pt
run_one() {
  local split=$1 name=$2 conf=$3 iou=$4
  "$PY" detect_twostream.py --weights "$W" \
    --source1 "$R/rgbt_data/yolodual/visible/$split" \
    --source2 "$R/rgbt_data/yolodual/infrared/$split" \
    --img-size 640 --conf-thres "$conf" --iou-thres "$iou" \
    --save-txt --save-conf --nosave --device 0 \
    --project runs/detect --name "$name" --exist-ok 2>&1 | tail -2
  echo "$name: $(ls runs/detect/$name/labels | wc -l) files, $(cat runs/detect/$name/labels/*.txt 2>/dev/null | wc -l) boxes"
}

echo "== val @ conf 0.02 / nms 0.7"
run_one val icafusion_val_lc 0.02 0.7
echo "== train @ conf 0.02 / nms 0.7（B2 训练标签）"
run_one train icafusion_train_lc 0.02 0.7
echo B3A_DONE

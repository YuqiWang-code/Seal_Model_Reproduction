#!/bin/bash
# 对 prompt_free 下某个预测目录算 8 项指标（val 或 test）。
# 用法: bash eval_maps.sh <maps 目录> <GT 目录> <输出目录>
set -u
R=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/cdrepro/bin/python
MAPS=$1
GT=$2
OUT=$3
mkdir -p "$OUT"
"$PY" "$R/evaluate.py" --pred_root "$MAPS" --gt_dir "$GT" --json_output "$OUT/metrics_four.json" > /dev/null 2>&1
"$PY" "$R/evaluate_small_targets.py" --pred_root "$MAPS" --gt_dir "$GT" --json_output "$OUT/metrics_small.json" > /dev/null 2>&1
"$PY" - "$OUT" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
four = json.loads((d / "metrics_four.json").read_text())
four = four[list(four)[0]] if "S" not in four else four
small = json.loads((d / "metrics_small.json").read_text())
merged = {
    "S": four["S"], "Fw": four.get("Fw", four.get("F")), "E": four["E"], "MAE": four["MAE"],
    **{k: small["metrics"][k] for k in ("IoU", "F1", "Pd", "Fa")},
}
(d / "metrics.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False))
print(json.dumps(merged, ensure_ascii=False))
PY

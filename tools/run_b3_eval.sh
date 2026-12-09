#!/bin/bash
# 等 B3 val 三个目录出完，逐个算 8 项指标并打印对照表。
set -u
R=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/cdrepro/bin/python
GT="$R/Seal_data/val/GT"
for TAG in 002 005 020; do
  MAP="$R/prompt_free/val_lc${TAG}_maps"
  OUT="$R/prompt_free/eval/val_lc${TAG}"
  while [ ! -f "$MAP/.done" ] && [ "$(ls "$MAP"/*.png 2>/dev/null | wc -l)" -lt 500 ]; do sleep 20; done
  echo "== val_lc${TAG}: $(ls "$MAP"/*.png 2>/dev/null | wc -l) 张"
  bash "$R/tools/eval_maps.sh" "$MAP" "$GT" "$OUT" > /dev/null 2>&1
done
"$PY" - "$R/prompt_free/eval" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
rows = []
for tag in ("002", "005", "020"):
    p = root / f"val_lc{tag}" / "metrics.json"
    if not p.is_file():
        continue
    d = json.loads(p.read_text())
    rows.append((tag, d))
keys = ["S", "Fw", "E", "MAE", "IoU", "F1", "Pd", "Fa"]
print("conf  " + "  ".join(f"{k:>9}" for k in keys))
for tag, d in rows:
    conf = {"002": "0.02", "005": "0.05", "020": "0.20"}[tag]
    print(f"{conf:>5} " + "  ".join(f"{d.get(k, float('nan')):9.5g}" for k in keys))
PY
echo B3_EVAL_DONE

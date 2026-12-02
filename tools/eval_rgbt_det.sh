#!/usr/bin/env bash
# Score a box-level RGB-T detector on Seal test with the project's fixed protocol.
#
#   tools/eval_rgbt_det.sh <method> <txt_dir> <out_root> [conf]
#
# Steps: rasterise YOLO-format txt -> 0/255 masks, then the two authoritative
# evaluators (root evaluate.py for S/Fw/E/MAE, evaluate_small_targets.py for
# IoU/F1/Pd/Fa).  Nothing here re-implements a metric.
set -euo pipefail

METHOD=${1:?method name}
TXT_DIR=${2:?dir with per-image .txt}
OUT_ROOT=${3:?output root}
CONF=${4:-0.25}

ROOT=/share_datasets/Seal_Model_Reproduction
PY=/home/yqwang/miniforge3/envs/fct_sam_seal/bin/python
GT=$ROOT/Seal_data/test/GT
IMGS=$ROOT/rgbt_data/yolodual/visible/test
MASKS=$OUT_ROOT/${METHOD}/test_masks

mkdir -p "$OUT_ROOT/${METHOD}"
echo "== rasterise $METHOD (conf >= $CONF)"
$PY "$ROOT/tools/det_txt_to_masks.py" --txt-dir "$TXT_DIR" --img-dir "$IMGS" \
    --out-dir "$MASKS" --conf "$CONF" --summary "$OUT_ROOT/${METHOD}/raster_summary.json"

echo "== four fixed metrics"
$PY "$ROOT/evaluate.py" --pred_root "$MASKS" --gt_dir "$GT" \
    --json_output "$OUT_ROOT/${METHOD}/metrics_four.json"

echo "== small-target metrics"
$PY "$ROOT/evaluate_small_targets.py" --pred_root "$MASKS" --gt_dir "$GT" \
    --json_output "$OUT_ROOT/${METHOD}/metrics_small.json"

$PY - "$OUT_ROOT/${METHOD}" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
four = json.loads((d / 'metrics_four.json').read_text())
small = json.loads((d / 'metrics_small.json').read_text())
merged = {**four, **small}
(d / 'metrics.json').write_text(json.dumps(merged, indent=2))
keys = ['S', 'Fw', 'E', 'MAE', 'IoU', 'F1', 'Pd', 'Fa']
print(json.dumps({k: merged.get(k) for k in keys}, indent=2))
PY

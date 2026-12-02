#!/usr/bin/env python
"""Pick a box detector's confidence threshold using the developer split only.

Box-level RGB-T detectors emit one box per detection; the Seal protocol scores
masks, so we rasterise the boxes into masks and then apply exactly the metrics
used for every other method (``AS1000Metrics``).  Doing that at several
confidence thresholds lets us choose the operating point on ``Seal_data/val``
and report ``Seal_data/test`` once -- the same "select on val" rule the
fully-supervised baselines follow.

Usage::

    python tools/sweep_det_conf.py --txt-dir runs/detect/x/labels \
        --img-dir ../../rgbt_data/yolodual/visible/val \
        --gt-dir  /share_datasets/Seal_Model_Reproduction/Seal_data/val/GT \
        --work     /tmp/sweep_x --confs 0.05 0.10 0.15 0.20 0.30

Only ``IoU/F1/Pd/Fa`` are computed here (they are the selection criteria and
the cheap ones); the four original metric functions are run once, on test, by
``tools/eval_rgbt_det.sh``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrics import AS1000Metrics  # noqa: E402


def load_boxes(txt: Path):
    boxes = []
    if not txt.exists():
        return boxes
    for line in txt.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        conf = float(parts[5]) if len(parts) >= 6 else 1.0
        boxes.append((*map(float, parts[1:5]), conf))
    return boxes


def rasterise(boxes, w, h, conf):
    mask = np.zeros((h, w), dtype=np.uint8)
    for cx, cy, bw, bh, c in boxes:
        if c < conf:
            continue
        x0 = max(0, int(round((cx - bw / 2) * w)))
        x1 = min(w, int(round((cx + bw / 2) * w)))
        y0 = max(0, int(round((cy - bh / 2) * h)))
        y1 = min(h, int(round((cy + bh / 2) * h)))
        if x1 <= x0:
            x1 = min(w, x0 + 1)
        if y1 <= y0:
            y1 = min(h, y0 + 1)
        mask[y0:y1, x0:x1] = 255
    return mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--txt-dir', required=True)
    ap.add_argument('--img-dir', required=True, help='images of the split being scored')
    ap.add_argument('--gt-dir', required=True)
    ap.add_argument('--work', default='/tmp/sweep_det_conf')
    ap.add_argument('--confs', nargs='+', type=float,
                    default=[0.05, 0.10, 0.15, 0.20, 0.30, 0.40])
    ap.add_argument('--json-output')
    a = ap.parse_args()

    txt_dir, img_dir, gt_dir = Path(a.txt_dir), Path(a.img_dir), Path(a.gt_dir)
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {'.jpg', '.png'})
    work = Path(a.work)
    rows = []
    for conf in a.confs:
        mask_dir = work / f'conf_{conf:.2f}'
        mask_dir.mkdir(parents=True, exist_ok=True)
        metric = AS1000Metrics()
        done = 0
        for img_path in imgs:
            gt_path = gt_dir / f'{img_path.stem}.png'
            if not gt_path.exists():
                continue
            with Image.open(img_path) as im:
                w, h = im.size
            boxes = load_boxes(txt_dir / f'{img_path.stem}.txt')
            mask = rasterise(boxes, w, h, conf)
            name = f'{img_path.stem}.png'
            Image.fromarray(mask).save(mask_dir / name)
            with Image.open(gt_path) as g:
                gt = np.array(g.convert('L')) > 127
            metric.update(mask > 127, gt)
            done += 1
        res = metric.get()
        row = {'conf': conf, 'images': done,
               'iou': round(res['IoU'], 5), 'f1': round(res['F1'], 5),
               'pd': round(res['Pd'], 5), 'fa': round(res['Fa'], 8)}
        rows.append(row)
        print(f"conf {conf:.2f}  n={done:5d}  IoU {res['IoU']:.5f}  F1 {res['F1']:.5f} "
              f" Pd {res['Pd']:.5f}  Fa {res['Fa']:.3e}", flush=True)
    best = max(rows, key=lambda r: r['iou'])
    print(f"\nbest by IoU: conf {best['conf']:.2f}  IoU {best['iou']:.5f}")
    if a.json_output:
        Path(a.json_output).write_text(json.dumps({'rows': rows, 'best': best}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

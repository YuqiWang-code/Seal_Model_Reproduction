#!/usr/bin/env python
"""Rasterise detection boxes into *confidence-valued* score maps.

The RGB-T baselines only output boxes with a confidence.  ``det_txt_to_masks.py``
fills them with 255, which is enough for the single-threshold eight metrics but
collapses the ROC / P-R sweep to one operating point.  This script writes instead

    pixel = round(confidence * 255)      (max over overlapping boxes, 0 = background)

so ``t = 128`` reproduces the binary map used by the tables (``conf >= 0.502``) and
the intermediate thresholds give a real curve.  Because we feed ``conf = 0.02``
predictions, every threshold in ``[0.02, 1]`` is available.

Expected txt lines (YOLO, normalised): ``cls cx cy w h conf``.
"""
import argparse
import glob
import os
import os.path as osp

import cv2
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--txt-dir', required=True)
    ap.add_argument('--gt-dir', required=True, help='GT PNG directory: file names and image sizes')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--floor', type=float, default=0.0, help='ignore boxes below this confidence')
    ap.add_argument('--ext', default='.jpg', help='used only to sanity-check nothing')
    return ap.parse_args()


def read_boxes(path, floor):
    if not osp.exists(path):
        return []
    out = []
    with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 6:
                continue
            try:
                cx, cy, w, h = (float(v) for v in parts[1:5])
                conf = float(parts[5])
            except ValueError:
                continue
            if conf < floor:
                continue
            out.append((cx, cy, w, h, conf))
    return out


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(args.gt_dir) if n.lower().endswith('.png'))
    total_boxes = 0
    for i, name in enumerate(names, 1):
        gt = cv2.imread(osp.join(args.gt_dir, name), cv2.IMREAD_GRAYSCALE)
        hgt, wgt = gt.shape[:2]
        canvas = np.zeros((hgt, wgt), dtype=np.uint8)
        stem = osp.splitext(name)[0]
        for cx, cy, w, h, conf in read_boxes(osp.join(args.txt_dir, stem + '.txt'), args.floor):
            x1 = int(round((cx - w / 2.0) * wgt))
            y1 = int(round((cy - h / 2.0) * hgt))
            x2 = int(round((cx + w / 2.0) * wgt))
            y2 = int(round((cy + h / 2.0) * hgt))
            if x2 <= x1:
                x2 = x1 + 1
            if y2 <= y1:
                y2 = y1 + 1
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(wgt, x2); y2 = min(hgt, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            val = int(round(min(1.0, max(0.0, conf)) * 255))
            val = max(val, 1)
            sub = canvas[y1:y2, x1:x2]
            np.maximum(sub, val, out=sub)
            total_boxes += 1
        cv2.imwrite(osp.join(args.out_dir, name), canvas)
        if i % 400 == 0:
            print(f'  {i}/{len(names)}', flush=True)
    print(f'wrote {len(names)} maps to {args.out_dir} ({total_boxes} boxes)')


if __name__ == '__main__':
    main()

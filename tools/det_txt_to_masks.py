#!/usr/bin/env python
"""Rasterise YOLO-style detection txt files into binary masks for the Seal protocol.

The four RGB-T comparison methods are box-level detectors, so they cannot produce a
per-pixel score map.  To score them with the same eight metrics as the mask-based
methods, every predicted box is filled and saved as a `0/255` PNG that matches the
Seal test GT in size and file name (threshold `>=128` is what the metric code uses,
so a filled box counts as predicted foreground).

Usage
-----
python tools/det_txt_to_masks.py \
    --txt-dir runs/seal_detect/icafusion_test/labels \
    --img-dir /share_datasets/Seal_Model_Reproduction/rgbt_data/yolodual/visible/test \
    --out-dir results/ICAFusion/Seal/det_test_maps \
    --conf 0.25 --summary results/ICAFusion/Seal/det_summary.json
"""
import argparse
import glob
import json
import os
import os.path as osp

import cv2
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--txt-dir', required=True, help='directory of YOLO txt files (normalised cx cy w h [conf])')
    ap.add_argument('--img-dir', required=True, help='image directory, used for size and file names')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--conf', type=float, default=0.25, help='confidence threshold')
    ap.add_argument('--min-box', type=int, default=1, help='drop boxes whose width or height rounds below this')
    ap.add_argument('--summary', default=None, help='optional JSON summary path')
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    imgs = sorted(glob.glob(osp.join(args.img_dir, '*')) +
                  glob.glob(osp.join(args.img_dir, '*.jpg')))
    imgs = sorted({p for p in imgs if p.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff'))})
    if not imgs:
        raise SystemExit('no images found in {}'.format(args.img_dir))

    n_boxes = 0
    n_empty = 0
    boxes_per_image = []
    for img_path in imgs:
        stem = osp.splitext(osp.basename(img_path))[0]
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(img_path)
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        txt = osp.join(args.txt_dir, stem + '.txt')
        kept = 0
        if osp.exists(txt):
            with open(txt, 'r') as f:
                for line in f:
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    vals = [float(x) for x in parts[1:]]
                    if len(vals) >= 5:
                        conf = vals[4]
                    else:
                        conf = 1.0
                    if conf < args.conf:
                        continue
                    cx, cy, bw, bh = vals[0], vals[1], vals[2], vals[3]
                    x0 = int(round((cx - bw / 2.0) * w))
                    x1 = int(round((cx + bw / 2.0) * w))
                    y0 = int(round((cy - bh / 2.0) * h))
                    y1 = int(round((cy + bh / 2.0) * h))
                    x0, x1 = max(0, x0), min(w, max(x1, x0 + args.min_box))
                    y0, y1 = max(0, y0), min(h, max(y1, y0 + args.min_box))
                    mask[y0:y1, x0:x1] = 255
                    kept += 1
        if kept == 0:
            n_empty += 1
        n_boxes += kept
        boxes_per_image.append(kept)
        cv2.imwrite(osp.join(args.out_dir, stem + '.png'), mask)

    summary = {
        'images': len(imgs),
        'boxes_kept': n_boxes,
        'images_without_box': n_empty,
        'conf_threshold': args.conf,
        'boxes_per_image_mean': float(np.mean(boxes_per_image)) if boxes_per_image else 0.0,
        'out_dir': args.out_dir,
    }
    print(json.dumps(summary, indent=2))
    if args.summary:
        os.makedirs(osp.dirname(args.summary), exist_ok=True)
        with open(args.summary, 'w') as f:
            json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()

#!/usr/bin/env python
"""Build RGB-T detection datasets for the 4 baselines from the Seal split.

Outputs (under --out, default /share_datasets/Seal_Model_Reproduction/rgbt_data):

  yolodual/                         # ICAFusion / CFT (YOLOv5 multispectral layout)
    visible/{train,val,test}/<stem>.jpg
    infrared/{train,val,test}/<stem>.jpg     # 16-bit T min-max -> 8 bit -> 3 channel
    labels/{train,val,test}/<stem>.txt       # cls cx cy w h   (normalised)
    seal_rgbt.yaml

  c2former/                         # C2Former (mmrotate DroneVehicle-style pairing)
    {train,val,test}/imgs/<stem>.jpg  <stem>_tir.jpg
    {train,val,test}/labels/<stem>_tir.txt   # x1 y1 x2 y2 x3 y3 x4 y4 seal 0

Boxes are the bounding boxes of the 8-connected ground-truth components, i.e. one
box per annotated seal -- exactly the target enumeration used by Pd/Fa.
"""
import argparse
import json
import os
import os.path as osp
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import yaml
from scipy import ndimage

SPLIT_DIR = {'train': 'train', 'val': 'val', 'test': 'test'}


def gt_boxes(gt_path):
    """8-connected components of the GT mask -> axis-aligned boxes."""
    gt = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
    if gt is None:
        raise IOError(gt_path)
    if gt.ndim == 3:
        gt = gt[:, :, 0]
    mask = gt > 127
    if not mask.any():
        return []
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    boxes = []
    for sl in ndimage.find_objects(labels):
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        boxes.append((x0, y0, x1, y1))          # exclusive stop, x1/y1 are +1 outside
    return boxes


def convert_one(job):
    stem, src_rgb, src_t, src_gt, root, split = job
    h = w = None
    # ground truth boxes
    boxes = gt_boxes(src_gt)
    # RGB -> jpg (same resolution as GT)
    rgb = cv2.imread(src_rgb, cv2.IMREAD_COLOR)
    if rgb is None:
        raise IOError(src_rgb)
    h, w = rgb.shape[:2]
    # thermal 16 bit -> uint8 -> 3 channel
    t = cv2.imread(src_t, cv2.IMREAD_UNCHANGED)
    if t is None:
        raise IOError(src_t)
    if t.ndim == 3:
        t = t[:, :, 0]
    t = t.astype(np.float32)
    lo, hi = float(t.min()), float(t.max())
    t8 = np.zeros_like(t, dtype=np.uint8) if hi <= lo else \
        ((t - lo) * (255.0 / (hi - lo))).round().clip(0, 255).astype(np.uint8)
    t3 = cv2.cvtColor(t8, cv2.COLOR_GRAY2BGR)

    yolo = osp.join(root, 'yolodual')
    c2f = osp.join(root, 'c2former', split)
    cv2.imwrite(osp.join(yolo, 'visible', split, stem + '.jpg'),
                rgb, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(osp.join(yolo, 'infrared', split, stem + '.jpg'),
                t3, [cv2.IMWRITE_JPEG_QUALITY, 95])

    lines = []
    for (x0, y0, x1, y1) in boxes:
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        lines.append('0 {:.6f} {:.6f} {:.6f} {:.6f}'.format(
            ((x0 + x1) / 2.0) / w, ((y0 + y1) / 2.0) / h, bw / w, bh / h))
    with open(osp.join(yolo, 'labels', split, stem + '.txt'), 'w') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))

    # mmrotate DroneVehicle-style pairing (8-point polygon, axis aligned)
    cv2.imwrite(osp.join(c2f, 'imgs', stem + '.jpg'), rgb, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(osp.join(c2f, 'imgs', stem + '_tir.jpg'), t3, [cv2.IMWRITE_JPEG_QUALITY, 95])
    poly = []
    for (x0, y0, x1, y1) in boxes:
        x1e, y1e = x1 - 1, y1 - 1        # inclusive pixel coordinates
        poly.append('{} {} {} {} {} {} {} {} seal 0'.format(
            x0, y0, x1e, y0, x1e, y1e, x0, y1e))
    with open(osp.join(c2f, 'labels', stem + '_tir.txt'), 'w') as f:
        f.write('\n'.join(poly) + ('\n' if poly else ''))
    return stem, len(boxes), w, h


def find_file(folder, stem, exts):
    for e in exts:
        p = osp.join(folder, stem + e)
        if osp.exists(p):
            return p
    raise IOError('{} not found in {} ({})'.format(stem, folder, exts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/share_datasets/Seal_Model_Reproduction/Seal_data')
    ap.add_argument('--out', default='/share_datasets/Seal_Model_Reproduction/rgbt_data')
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()

    for split in SPLIT_DIR:
        for sub in [osp.join('yolodual', 'visible', split),
                    osp.join('yolodual', 'infrared', split),
                    osp.join('yolodual', 'labels', split),
                    osp.join('c2former', split, 'imgs'),
                    osp.join('c2former', split, 'labels')]:
            os.makedirs(osp.join(args.out, sub), exist_ok=True)

    summary = {}
    for split in SPLIT_DIR:
        gt_dir = osp.join(args.data, split, 'GT')
        stems = sorted(osp.splitext(f)[0] for f in os.listdir(gt_dir) if f.lower().endswith('.png'))
        jobs = [(s,
                 find_file(osp.join(args.data, split, 'RGB'), s, ['.jpg', '.png', '.JPG']),
                 find_file(osp.join(args.data, split, 'T'), s, ['.tif', '.tiff', '.png']),
                 osp.join(gt_dir, s + '.png'),
                 args.out, split) for s in stems]
        n_box = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, (stem, n, w, h) in enumerate(ex.map(convert_one, jobs, chunksize=8), 1):
                n_box += n
                if i % 500 == 0:
                    print('  {}: {}/{}'.format(split, i, len(jobs)), flush=True)
        summary[split] = dict(images=len(stems), boxes=n_box, width=w, height=h)
        print('[{}] {} images, {} boxes, {}x{}'.format(split, len(stems), n_box, w, h), flush=True)

    yml = dict(
        path=osp.join(args.out, 'yolodual'),
        train_rgb=osp.join(args.out, 'yolodual', 'visible', 'train'),
        val_rgb=osp.join(args.out, 'yolodual', 'visible', 'val'),
        train_ir=osp.join(args.out, 'yolodual', 'infrared', 'train'),
        val_ir=osp.join(args.out, 'yolodual', 'infrared', 'val'),
        nc=1, names=['seal'])
    with open(osp.join(args.out, 'yolodual', 'seal_rgbt.yaml'), 'w') as f:
        yaml.safe_dump(yml, f, sort_keys=False)
    with open(osp.join(args.out, 'prepare_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

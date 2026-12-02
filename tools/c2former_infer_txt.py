"""Dump C2Former (mmrotate) detections as YOLO-style txt, one file per test image.

Rotated boxes are reduced to their axis-aligned bounding rectangle, because the
Seal scoring pipeline (evaluate.py + evaluate_small_targets.py) works on masks:
tools/det_txt_to_masks.py rasterises these txt files into 0/255 PNGs.

Run on RSML-1 inside the C2Former checkout, in the rgbt_mm env:
  python /data/seal_rgbt/tools/c2former_infer_txt.py \
      --config configs/s2anet/s2anet_c2former_seal.py \
      --checkpoint /data/seal_rgbt/runs/c2former_seal/latest.pth \
      --split test --out /data/seal_rgbt/preds/c2former_test_txt
"""
import argparse
import os
import os.path as osp

import cv2
import numpy as np

import mmcv
import torch
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint
from mmdet.datasets.pipelines import Compose
from mmdet.models import build_detector
import mmrotate  # noqa: F401  (registers the rotated heads/backbones into mmdet registries)


def load_model(config, checkpoint, device='cuda:0'):
    """This mmrotate fork ships no ``init_detector``; build + load by hand."""
    cfg = mmcv.Config.fromfile(config)
    model = build_detector(cfg.model, train_cfg=None, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, checkpoint, map_location='cpu')
    model.CLASSES = tuple(cfg.get('classes', ('seal',)))
    model.cfg = cfg
    model.to(device)
    model.eval()
    return model


def infer_one(model, img_path, tir_path, stem, device='cuda:0'):
    cfg = model.cfg
    test_pipeline = [dict(type='LoadPairedImageFromFile')] + \
        [t for t in cfg.data.test.pipeline if t['type'] != 'LoadPairedImageFromFile']
    test_pipeline = Compose(test_pipeline)
    data = dict(img_info=dict(filename=img_path, filename_tir=tir_path),
                img_prefix=None, img_id=stem)
    data = test_pipeline(data)
    data = collate([data], samples_per_gpu=1)
    if next(model.parameters()).is_cuda:
        # scatter() wants a GPU *index*, not the 'cuda:0' string
        idx = torch.device(device).index or 0
        data = scatter(data, [idx])[0]
    with __import__('torch').no_grad():
        result = model(return_loss=False, rescale=True, **data)
    return result[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data-root', default='/data/seal_rgbt/rgbt_data/c2former')
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', required=True)
    ap.add_argument('--conf', type=float, default=0.05)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    model = load_model(args.config, args.checkpoint, args.device)
    img_dir = osp.join(args.data_root, args.split, 'imgs')
    os.makedirs(args.out, exist_ok=True)

    stems = sorted(f[:-4] for f in os.listdir(img_dir) if f.endswith('.jpg') and not f.endswith('_tir.jpg'))
    print('images:', len(stems), flush=True)
    for i, stem in enumerate(stems):
        img_path = osp.join(img_dir, stem + '.jpg')
        tir_path = osp.join(img_dir, stem + '_tir.jpg')
        h, w = cv2.imread(img_path, cv2.IMREAD_UNCHANGED).shape[:2]
        boxes = infer_one(model, img_path, tir_path, stem, args.device)
        rows = []
        # mmrotate returns one array per class: (N, 6) = cx, cy, w, h, angle, score
        per_class = boxes if isinstance(boxes, (list, tuple)) else [boxes]
        for arr in per_class:
            arr = np.asarray(arr, dtype=np.float64)
            if arr.size == 0:
                continue
            arr = arr.reshape(-1, arr.shape[-1])
            for row in arr:
                if row[5] < args.conf:
                    continue
                cx, cy, bw, bh, angle = (float(v) for v in row[:5])
                score = float(row[5])
                # rotated box -> axis-aligned extent
                c, s = np.cos(angle), np.sin(angle)
                ex = abs(bw * c) + abs(bh * s)
                ey = abs(bw * s) + abs(bh * c)
                rows.append('0 %.6f %.6f %.6f %.6f %.6f' % (
                    cx / w, cy / h, ex / w, ey / h, score))
        with open(osp.join(args.out, stem + '.txt'), 'w') as f:
            f.write('\n'.join(rows) + ('\n' if rows else ''))
        if (i + 1) % 200 == 0:
            print('done', i + 1, flush=True)
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()

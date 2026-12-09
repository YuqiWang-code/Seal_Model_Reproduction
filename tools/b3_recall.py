"""B3 分析：低阈值检测器框的召回上限（框级 IoU@0.5，一对一匹配）。"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/share_datasets/Seal_Model_Reproduction")
sys.path.insert(0, str(ROOT / "tools"))
from b2_refine import read_gt_boxes, read_det_boxes, xywh_to_xyxy, iou_matrix  # noqa: E402


def recall_at(gt, det, conf, iou_thr=0.5):
    tp = n_gt = n_pred = 0
    for stem, g in gt.items():
        n_gt += len(g)
        d = det.get(stem)
        if d is None or len(d) == 0:
            continue
        sel = d[d[:, 4] >= conf]
        n_pred += len(sel)
        if len(sel) == 0 or len(g) == 0:
            continue
        m = iou_matrix(xywh_to_xyxy(sel), g)
        used_d, used_g = set(), set()
        for flat in np.argsort(-m, axis=None):
            i, j = np.unravel_index(flat, m.shape)
            if m[i, j] < iou_thr:
                break
            if i in used_d or j in used_g:
                continue
            used_d.add(i)
            used_g.add(j)
            tp += 1
    return tp / max(n_gt, 1), tp / max(n_pred, 1), n_pred / max(len(gt), 1)


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    gt = read_gt_boxes(split)
    det = read_det_boxes(ROOT / f"rgbt_baselines/ICAFusion/runs/detect/icafusion_{split}_lc/labels", 0.0)
    print(f"{split}: {len(gt)} 图 / {sum(len(v) for v in gt.values())} GT 框 / "
          f"{sum(len(v) for v in det.values())} 预测框(conf>=0)")
    print(f"{'conf':>6} {'recall@.5':>10} {'prec':>8} {'框/图':>8}")
    for conf in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50):
        r, p, per = recall_at(gt, det, conf)
        print(f"{conf:6.2f} {r:10.4f} {p:8.4f} {per:8.2f}")


if __name__ == "__main__":
    main()

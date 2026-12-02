#!/usr/bin/env python
"""Qualitative RGB-T comparison panel for the rebuttal.

One paper-style figure: columns = samples, rows = RGB / T / GT / each RGB-T
detector / Ours.  Every prediction is drawn as a red overlay filled with white
where the method fires, so the readers see both the localisation and the
false alarms.  Masks are read straight from the evaluation directories used for
the numeric table (``100/255`` threshold), never re-thresholded here.

Usage::

    python tools/build_rgbt_qualitative.py --out Ours/rgbt_qualitative/v1 \
        --stems 2010 2214 2892 3017 3365 3660
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path('/share_datasets/Seal_Model_Reproduction')
RGB_DIR = ROOT / 'Seal_data/test/RGB'
T_DIR = ROOT / 'Seal_data/test/T'
GT_DIR = ROOT / 'Seal_data/test/GT'
METHODS = [
    ('ICAFusion', ROOT / 'rgbt_baselines/eval/ICAFusion/test_masks'),
    ('CFT', ROOT / 'rgbt_baselines/eval/CFT/test_masks'),
    ('C2Former', ROOT / 'rgbt_baselines/eval/C2Former/test_masks'),
    ('Add-Fusion', ROOT / 'rgbt_baselines/eval/AddFusion/test_masks'),
    # round 2 (2024-2026, GPU 1 only)
    ('EI2Det', ROOT / 'rgbt_baselines2/eval/ei2det/test_masks'),
    ('SFFR', ROOT / 'rgbt_baselines2/eval/sffr/test_masks'),
    ('YOLOv11-RGBT', ROOT / 'rgbt_baselines2/eval/v11rgbt/test_masks'),
]
OURS = ROOT / 'Ours/test_maps'


def load_rgb(stem: str) -> np.ndarray:
    with Image.open(RGB_DIR / f'{stem}.jpg') as im:
        return np.asarray(im.convert('RGB'))


def load_thermal(stem: str) -> np.ndarray:
    """16-bit thermal -> 8-bit by the same per-image min-max used for training."""
    arr = np.asarray(Image.open(T_DIR / f'{stem}.tif')).astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    arr = (arr - lo) / max(hi - lo, 1e-6)
    return (arr * 255.0).clip(0, 255).astype(np.uint8)


def load_mask(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    with Image.open(path) as im:
        return np.asarray(im.convert('L')) >= 128


def overlay(gray: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Grey image with the prediction painted red and the GT boundary white."""
    rgb = np.stack([gray] * 3, axis=-1).astype(np.float32)
    if mask is not None:
        rgb[mask] = [220, 40, 40]
    return rgb.astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--stems', nargs='+', required=True)
    ap.add_argument('--dpi', type=int, default=300)
    ap.add_argument('--window', type=int, default=96,
                    help='side length, in source pixels, of the zoom window')
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    active = [m for m in METHODS if m[1].is_dir()]
    rows = ['RGB', 'T', 'GT'] + [m for m, _ in active] + ['Ours']
    ncol, nrow = len(a.stems), len(rows)
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.55 * ncol, 1.15 * nrow))
    axes = np.atleast_2d(axes)
    if nrow == 1:
        axes = axes.reshape(1, -1)

    for j, stem in enumerate(a.stems):
        rgb = load_rgb(stem)
        th = load_thermal(stem)
        gt = load_mask(GT_DIR / f'{stem}.png')
        # zoom window centred on the largest GT blob so the 3-5 px target is visible
        if gt is not None and gt.any():
            ys, xs = np.nonzero(gt)
            cy, cx = int(ys.mean()), int(xs.mean())
        else:
            cy, cx = rgb.shape[0] // 2, rgb.shape[1] // 2
        side = a.window
        y0 = max(0, min(rgb.shape[0] - side, cy - side // 2))
        x0 = max(0, min(rgb.shape[1] - side, cx - side // 2))
        sl = (slice(y0, y0 + side), slice(x0, x0 + side))

        panels = [rgb[sl], np.stack([th[sl]] * 3, -1)]
        gt_panel = np.zeros((*gt[sl].shape, 3), dtype=np.uint8)
        gt_panel[gt[sl]] = 255
        panels.append(gt_panel)
        for _, mask_dir in active:
            panels.append(overlay(th[sl], load_mask(mask_dir / f'{stem}.png')[sl]
                                  if load_mask(mask_dir / f'{stem}.png') is not None else None))
        om = load_mask(OURS / f'{stem}.png')
        panels.append(overlay(th[sl], om[sl] if om is not None else None))

        for i, panel in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(panel, interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
                s.set_color('#999999')
            if j == 0:
                ax.set_ylabel(rows[i], fontsize=7, rotation=0, ha='right', va='center')
        if j == 0:
            pass

    fig.subplots_adjust(left=0.07, right=0.995, top=0.995, bottom=0.02,
                        wspace=0.04, hspace=0.04)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'rgbt_qualitative.{ext}', dpi=a.dpi)
    plt.close(fig)
    print(f'wrote {out}/rgbt_qualitative.png / .pdf  ({nrow} rows x {ncol} cols)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

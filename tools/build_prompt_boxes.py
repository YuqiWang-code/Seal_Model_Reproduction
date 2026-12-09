"""Build a shadow Seal-test root whose `box/` holds ICAFusion predictions instead of GT.

Purpose: run the Ours 1105 checkpoint with detector-proposed boxes as the SAM3
geometric prompt, i.e. a prompt-free (no GT box, no GT count) variant.

Layout produced (all RGB/T/GT are symlinks to the real test split):
    <OUT>/RGB/<stem>.jpg, <OUT>/T/<stem>.tif, <OUT>/GT/<stem>.png
    <OUT>/box/<stem>.txt   # pixel xyxy, one box per line (format of Ours/RS/data.py:101)

Rules
  * ICAFusion test labels are `cls xc yc w h conf`, normalised on the original image.
  * Keep conf >= CONF (the operating point chosen on Seal val for that row: 0.20).
  * If an image ends up with no box (13 of 1,983 have no detection at all), fall back
    to the whole-image box -- "the detector proposed nothing", so the decoder may look
    at the entire tile. Never write an empty file: read_boxes() raises on those.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

ROOT = Path("/share_datasets/Seal_Model_Reproduction")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path,
                    default=ROOT / "rgbt_baselines/ICAFusion/runs/detect/icafusion_test/labels")
    ap.add_argument("--src", type=Path, default=ROOT / "Seal_data/test")
    ap.add_argument("--out", type=Path, default=ROOT / "prompt_free/test")
    ap.add_argument("--conf", type=float, default=0.20)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for sub, exts in (("RGB", (".jpg", ".png")), ("T", (".tif", ".png")), ("GT", (".png",))):
        dst_dir = args.out / sub
        dst_dir.mkdir(exist_ok=True)
        for f in (args.src / sub).iterdir():
            if f.suffix.lower() not in exts:
                continue
            link = dst_dir / f.name
            if not link.exists():
                link.symlink_to(f.resolve())

    gts = sorted((args.src / "GT").glob("*.png"))
    w, h = Image.open(gts[0]).size
    print(f"image size: {w}x{h}   images: {len(gts)}")

    box_dir = args.out / "box"
    box_dir.mkdir(exist_ok=True)
    n_kept = n_fallback = n_total = 0
    for gt in gts:
        stem = gt.stem
        boxes: list[tuple[float, float, float, float]] = []
        lp = args.labels / f"{stem}.txt"
        if lp.is_file():
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 6:
                    continue
                if float(parts[5]) < args.conf:
                    continue
                xc, yc, bw, bh = (float(v) for v in parts[1:5])
                x1, x2 = (xc - bw / 2) * w, (xc + bw / 2) * w
                y1, y2 = (yc - bh / 2) * h, (yc + bh / 2) * h
                x1, x2 = max(0.0, min(w - 1.0, x1)), max(0.0, min(w - 1.0, x2))
                y1, y2 = max(0.0, min(h - 1.0, y1)), max(0.0, min(h - 1.0, y2))
                if x2 - x1 < 2.0:                      # keep tiny boxes legal
                    x1, x2 = max(0.0, x1 - 1.0), min(w - 1.0, x1 + 2.0)
                if y2 - y1 < 2.0:
                    y1, y2 = max(0.0, y1 - 1.0), min(h - 1.0, y1 + 2.0)
                boxes.append((x1, y1, x2, y2))
        if boxes:
            n_kept += 1
        else:
            boxes = []
            n_fallback += 1
        n_total += len(boxes)
        (box_dir / f"{stem}.txt").write_text(
            "".join(f"{a:.2f} {b:.2f} {c:.2f} {d:.2f}\n" for a, b, c, d in boxes),
            encoding="utf-8",
        )

    print(f"wrote {len(gts)} box files | with detections {n_kept} | whole-image fallback {n_fallback}")
    print(f"total boxes {n_total}  (mean {n_total / len(gts):.2f} per image)")
    print(f"out: {args.out}")


if __name__ == "__main__":
    main()

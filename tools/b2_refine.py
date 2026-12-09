"""B2 框精修头：检测器框 + 局部 RGB/T 补丁 → 修正后的框。

训练对来自 Seal train（检测器框 ↔ GT 框），模型选择只看 Seal val 的框级 IoU。
输出：best 权重 + 指定 split 的精修框（YOLO 归一化 cxcywh，带 conf 列）。

用法:
  python b2_refine.py --mode train
  python b2_refine.py --mode apply --split val  --labels <detector labels dir> --out <dir>
  python b2_refine.py --mode apply --split test --labels <detector labels dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path("/share_datasets/Seal_Model_Reproduction")
IMG_W, IMG_H = 622, 417
PATCH = 32


def read_gt_boxes(split: str) -> dict[str, np.ndarray]:
    """GT 框（像素 xyxy）。box 目录缺失时从 GT 掩码的连通域推。"""
    box_dir = ROOT / "Seal_data" / split / "box"
    out: dict[str, np.ndarray] = {}
    if box_dir.is_dir() and any(box_dir.glob("*.txt")):
        for p in sorted(box_dir.glob("*.txt")):
            rows = []
            for line in p.read_text(encoding="utf-8").splitlines():
                parts = line.replace(",", " ").split()
                if len(parts) < 4:
                    continue
                x1, y1, x2, y2 = (float(v) for v in parts[:4])
                if x2 > x1 and y2 > y1:
                    rows.append((x1, y1, x2, y2))
            out[p.stem] = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
        return out
    import cv2

    for p in sorted((ROOT / "Seal_data" / split / "GT").glob("*.png")):
        m = (np.asarray(Image.open(p).convert("L")) > 127).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        rows = [(s[0], s[1], s[0] + s[2], s[1] + s[3]) for s in stats[1:] if s[4] >= 1]
        out[p.stem] = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
    return out


def read_det_boxes(labels_dir: Path, conf_min: float) -> dict[str, np.ndarray]:
    """检测器输出（归一化 cxcywh + conf）→ **像素** cxcywh + conf。"""
    out: dict[str, np.ndarray] = {}
    for p in sorted(labels_dir.glob("*.txt")):
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 6:
                continue
            cx, cy, w, h, conf = (float(v) for v in parts[1:6])
            if conf < conf_min:
                continue
            rows.append((cx * IMG_W, cy * IMG_H, w * IMG_W, h * IMG_H, conf))
        out[p.stem] = np.asarray(rows, dtype=np.float64).reshape(-1, 5)
    return out


def xywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    cx, cy, w, h = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def match_pairs(gt: dict, det: dict, min_iou: float = 0.05) -> list[tuple[str, int, int]]:
    """每对 (stem, det_index, gt_index)，一对一：先按 IoU 从高到低贪心分配。"""
    pairs = []
    for stem, g in gt.items():
        d = det.get(stem)
        if d is None or len(d) == 0 or len(g) == 0:
            continue
        db = xywh_to_xyxy(d)
        m = iou_matrix(db, g)
        used_g, used_d = set(), set()
        for flat in np.argsort(-m, axis=None):
            i, j = np.unravel_index(flat, m.shape)
            if m[i, j] < min_iou:
                break
            if i in used_d or j in used_g:
                continue
            used_d.add(i)
            used_g.add(j)
            pairs.append((stem, int(i), int(j)))
    return pairs


def load_pair_images(stem: str, split: str) -> np.ndarray:
    """RGB + T 各 3 通道，返回 CHW float32 [0,1]，尺寸 IMG_H×IMG_W。"""
    rgb = Image.open(ROOT / "Seal_data" / split / "RGB" / f"{stem}.jpg").convert("RGB")
    t = np.asarray(Image.open(ROOT / "Seal_data" / split / "T" / f"{stem}.tif")).astype(np.float32)
    if t.ndim == 3:
        t = t[..., 0]
    lo, hi = float(t.min()), float(t.max())
    t8 = np.zeros_like(t, dtype=np.uint8) if hi <= lo else ((t - lo) / (hi - lo) * 255.0).round().astype(np.uint8)
    timg = Image.fromarray(t8).convert("RGB")
    if rgb.size != (IMG_W, IMG_H):
        rgb = rgb.resize((IMG_W, IMG_H), Image.BILINEAR)
        timg = timg.resize((IMG_W, IMG_H), Image.BILINEAR)
    arr = np.concatenate([np.asarray(rgb), np.asarray(timg)], axis=2).astype(np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


def crop_patch(img: np.ndarray, box_xyxy: np.ndarray, pad: float = 2.5) -> np.ndarray:
    cx = (box_xyxy[0] + box_xyxy[2]) / 2.0
    cy = (box_xyxy[1] + box_xyxy[3]) / 2.0
    side = max(box_xyxy[2] - box_xyxy[0], box_xyxy[3] - box_xyxy[1]) * pad
    side = max(side, 16.0)
    half = side / 2.0
    x1, y1 = cx - half, cy - half
    x2, y2 = cx + half, cy + half
    ch, cw = img.shape[1], img.shape[2]
    # 先整体内移到图像内，再采样（避免补黑边）
    if x1 < 0:
        x2 -= x1; x1 = 0.0
    if y1 < 0:
        y2 -= y1; y1 = 0.0
    if x2 > cw:
        x1 -= (x2 - cw); x2 = float(cw)
    if y2 > ch:
        y1 -= (y2 - ch); y2 = float(ch)
    x1, y1 = max(x1, 0.0), max(y1, 0.0)
    xs = np.clip(np.arange(PATCH) / PATCH * (x2 - x1) + x1, 0, cw - 1).astype(np.int32)
    ys = np.clip(np.arange(PATCH) / PATCH * (y2 - y1) + y1, 0, ch - 1).astype(np.int32)
    return img[:, ys][:, :, xs]


class RefineNet(nn.Module):
    def __init__(self, ch: int = 6):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(nn.Linear(64 + 4, 96), nn.ReLU(inplace=True), nn.Linear(96, 4))

    def forward(self, patch: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        f = self.body(patch).mean(dim=(2, 3))
        return self.head(torch.cat([f, box], dim=1))


def deltas_to_boxes(det_xyxy: np.ndarray, d: np.ndarray) -> np.ndarray:
    """(dcx, dcy, log dw, log dh) → 像素 xyxy。位移以框宽/高为单位。"""
    w = np.maximum(det_xyxy[..., 2] - det_xyxy[..., 0], 1.0)
    h = np.maximum(det_xyxy[..., 3] - det_xyxy[..., 1], 1.0)
    cx = (det_xyxy[..., 0] + det_xyxy[..., 2]) / 2.0 + d[..., 0] * w
    cy = (det_xyxy[..., 1] + det_xyxy[..., 3]) / 2.0 + d[..., 1] * h
    nw = w * np.exp(np.clip(d[..., 2], -1.5, 1.5))
    nh = h * np.exp(np.clip(d[..., 3], -1.5, 1.5))
    return np.stack([cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2], axis=-1)


def build_dataset(split: str, det: dict, gt: dict, min_iou: float):
    pairs = match_pairs(gt, det, min_iou=min_iou)
    cache: dict[str, np.ndarray] = {}
    patches, boxes, targets = [], [], []
    for stem, di, gi in pairs:
        if stem not in cache:
            cache[stem] = load_pair_images(stem, split)
        img = cache[stem]
        db = xywh_to_xyxy(det[stem][di])
        gb = gt[stem][gi]
        patches.append(crop_patch(img, db))
        boxes.append(db)
        targets.append(gb)
    return (np.stack(patches).astype(np.float32), np.asarray(boxes, dtype=np.float32),
            np.asarray(targets, dtype=np.float32))


def box_loss(pred_xyxy: torch.Tensor, gt_xyxy: torch.Tensor) -> torch.Tensor:
    inter_x1 = torch.maximum(pred_xyxy[:, 0], gt_xyxy[:, 0])
    inter_y1 = torch.maximum(pred_xyxy[:, 1], gt_xyxy[:, 1])
    inter_x2 = torch.minimum(pred_xyxy[:, 2], gt_xyxy[:, 2])
    inter_y2 = torch.minimum(pred_xyxy[:, 3], gt_xyxy[:, 3])
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    ap = (pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp(min=0) * (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp(min=0)
    ag = (gt_xyxy[:, 2] - gt_xyxy[:, 0]) * (gt_xyxy[:, 3] - gt_xyxy[:, 1])
    return (1 - inter / (ap + ag - inter).clamp(min=1e-6)).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "apply"], default="train")
    ap.add_argument("--split", default="val")
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "prompt_free" / "b2" / "best.pt")
    ap.add_argument("--det_conf", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_iou", type=float, default=0.05)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.manual_seed(0)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.mode == "train":
        det_train = read_det_boxes(ROOT / "rgbt_baselines/ICAFusion/runs/detect/icafusion_train_lc/labels", args.det_conf)
        gt_train = read_gt_boxes("train")
        det_val = read_det_boxes(ROOT / "rgbt_baselines/ICAFusion/runs/detect/icafusion_val_lc/labels", args.det_conf)
        gt_val = read_gt_boxes("val")
        print(f"train: {len(det_train)} 图 / {sum(len(v) for v in det_train.values())} 框；"
              f"val: {len(det_val)} 图 / {sum(len(v) for v in det_val.values())} 框")

        ptr, btr, ttr = build_dataset("train", det_train, gt_train, args.min_iou)
        pva, bva, tva = build_dataset("val", det_val, gt_val, args.min_iou)
        print(f"配对数 train {len(ptr)} / val {len(pva)}")

        base_tr = iou_matrix(btr, ttr).diagonal().mean()
        base_va = iou_matrix(bva, tva).diagonal().mean()
        print(f"精修前平均框 IoU: train {base_tr:.4f}  val {base_va:.4f}")

        net = RefineNet().to(device)
        opt = torch.optim.Adam(net.parameters(), lr=args.lr)
        best = -1.0
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        for ep in range(1, args.epochs + 1):
            net.train()
            order = np.random.permutation(len(ptr))
            tot = 0.0
            for i in range(0, len(order), args.batch):
                idx = order[i:i + args.batch]
                pb = torch.from_numpy(ptr[idx]).to(device)
                bb = torch.from_numpy(btr[idx]).to(device)
                tb = torch.from_numpy(ttr[idx]).to(device)
                norm = bb / torch.tensor([IMG_W, IMG_H, IMG_W, IMG_H], device=device)
                d = net(pb, norm)
                # 可微地由 delta 还原框，直接算 IoU 损失
                w = (bb[:, 2] - bb[:, 0]).clamp(min=1.0)
                h = (bb[:, 3] - bb[:, 1]).clamp(min=1.0)
                cx = (bb[:, 0] + bb[:, 2]) / 2 + d[:, 0] * w
                cy = (bb[:, 1] + bb[:, 3]) / 2 + d[:, 1] * h
                nw = w * torch.exp(d[:, 2].clamp(-1.5, 1.5))
                nh = h * torch.exp(d[:, 3].clamp(-1.5, 1.5))
                pred = torch.stack([cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2], dim=1)
                loss = box_loss(pred, tb) + 0.1 * F.smooth_l1_loss(d, torch.zeros_like(d))
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * len(idx)
            net.eval()
            with torch.no_grad():
                pb = torch.from_numpy(pva).to(device)
                bb = torch.from_numpy(bva).to(device)
                d = net(pb, bb / torch.tensor([IMG_W, IMG_H, IMG_W, IMG_H], device=device)).cpu().numpy()
            pred_va = deltas_to_boxes(bva, d)
            va_iou = iou_matrix(pred_va, tva).diagonal().mean()
            rec = float((iou_matrix(pred_va, tva).diagonal() >= 0.5).mean())
            print(f"ep {ep:02d} loss {tot / len(ptr):.4f}  val_box_iou {va_iou:.4f}  val_rec@.5 {rec:.4f}")
            if va_iou > best:
                best = va_iou
                torch.save({"net": net.state_dict(), "val_iou": float(va_iou), "epoch": int(ep)}, args.ckpt)
                print(f"  -> best {best:.4f}")
        print(f"B2 完成，best val box IoU {best:.4f}，权重 {args.ckpt}")
        return

    det = read_det_boxes(args.labels, args.det_conf)
    net = RefineNet().to(device)
    net.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=False)["net"])
    net.eval()
    args.out.mkdir(parents=True, exist_ok=True)
    n = 0
    for stem, d in sorted(det.items()):
        if len(d) == 0:
            (args.out / f"{stem}.txt").write_text("", encoding="utf-8")
            continue
        img = load_pair_images(stem, args.split)
        boxes = xywh_to_xyxy(d)
        patches = np.stack([crop_patch(img, b) for b in boxes]).astype(np.float32)
        with torch.no_grad():
            p = torch.from_numpy(patches).to(device)
            b = torch.from_numpy(boxes.astype(np.float32)).to(device)
            delta = net(p, b / torch.tensor([IMG_W, IMG_H, IMG_W, IMG_H], device=device)).cpu().numpy()
        ref = deltas_to_boxes(boxes, delta)
        ref[:, [0, 2]] = ref[:, [0, 2]].clip(0, IMG_W)
        ref[:, [1, 3]] = ref[:, [1, 3]].clip(0, IMG_H)
        lines = []
        for (x1, y1, x2, y2), conf in zip(ref, d[:, 4]):
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            lines.append(f"0 {(x1 + x2) / 2 / IMG_W:.6f} {(y1 + y2) / 2 / IMG_H:.6f} "
                         f"{(x2 - x1) / IMG_W:.6f} {(y2 - y1) / IMG_H:.6f} {conf:.6f}")
        (args.out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        n += len(lines)
    print(f"精修框已写入 {args.out}（{n} 个框）")


if __name__ == "__main__":
    main()

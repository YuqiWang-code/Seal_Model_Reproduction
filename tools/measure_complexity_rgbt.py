"""Measure Params / GFLOPs / FPS for the RGB-T detection baselines (xlsx rows 35-41).

Protocol (recorded in docs/RGBT_Seal实验记录.md):
  * input is the method's own operating resolution: dual 3x640x640 (RGB + thermal)
    for the two-stream detectors, 4x640x640 for the RGBT-fusion YOLOv11 variant;
  * FP32, batch 1, single RTX 5090, GPU clock warmed before timing;
  * Params  = every nn.Parameter (not thop's count);
  * GFLOPs  = multiply-accumulates from torch.utils.flop_counter.FlopCounterMode,
    i.e. the same "FLOPs = MACs" convention used for rows 21-32;
  * FPS     = 1 / median latency of 100 timed forwards (best of 3 rounds, 50 warm-ups each).

usage:  CUDA_VISIBLE_DEVICES=1 python tools/measure_complexity_rgbt.py --kind icafusion \
            --json results/complexity/icafusion.json
"""
import argparse
import json
import os
import os.path as osp
import statistics
import sys
import time

import torch

ROOT = '/share_datasets/Seal_Model_Reproduction'

# kind -> (repo dir under rgbt_baselines/, weights path, forward style)
KINDS = {
    'icafusion': ('ICAFusion', 'runs/seal/icafusion_640/weights/best.pt', 'two'),
    'cft': ('CFT', 'runs/seal/cft_640/weights/best.pt', 'two'),
    'addfusion': ('CFT', 'runs/seal/addfusion_640/weights/best.pt', 'two'),
    'sffr': ('../rgbt_baselines2/SFFR', 'runs/seal/sffr_640/weights/best.pt', 'two'),
    'ei2det': ('../rgbt_baselines2/EI2Det', 'runs/seal/ei2det_640/weights/best.pt', 'two'),
    'v11rgbt': ('../rgbt_baselines2/YOLOv11-RGBT', 'runs/seal/v11rgbt_640/weights/best.pt', 'quad'),
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True, choices=sorted(KINDS))
    ap.add_argument('--json', required=True)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--rounds', type=int, default=3)
    return ap.parse_args()


def load_model(kind):
    repo, wrel, style = KINDS[kind]
    repo_dir = osp.join(ROOT, 'rgbt_baselines', repo) if not repo.startswith('..') \
        else osp.normpath(osp.join(ROOT, 'rgbt_baselines', repo))
    sys.path.insert(0, repo_dir)
    os.chdir(repo_dir)
    weights = osp.join(repo_dir, wrel)
    ckpt = torch.load(weights, map_location='cpu')
    model = ckpt['model'].float().eval()
    # NOTE: keep the YOLOv5-style Model WRAPPER for the two-stream forks -- their
    # signature is Model.forward(x, x2, augment=False, profile=False); unwrapping to
    # `.model` (a plain Sequential) loses the second-stream input.
    model = model.eval()
    return model, style, repo_dir


def make_inputs(style):
    if style == 'two':
        return [torch.randn(1, 3, 640, 640), torch.randn(1, 3, 640, 640)]
    if style == 'quad':
        return [torch.randn(1, 4, 640, 640)]
    raise SystemExit('unknown style ' + style)


def main():
    a = parse_args()
    model, style, repo_dir = load_model(a.kind)
    dev = torch.device('cuda:0')
    model = model.to(dev)
    xs = [x.to(dev) for x in make_inputs(style)]

    n_par = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def fwd():
        with torch.no_grad():
            out = model(*xs) if style == 'two' else model(xs[0])
        return out


    # ---- MACs (FlopCounterMode counts multiply-accumulates for conv/matmul) ----
    from torch.utils.flop_counter import FlopCounterMode
    fc = FlopCounterMode(display=False)
    with fc:
        fwd()
    macs = fc.get_total_flops()          # torch reports 2 * MACs for conv/matmul
    gflops = macs / 2 / 1e9

    # ---- warm the GPU clock, then time ----
    for _ in range(200):
        fwd()
    torch.cuda.synchronize()
    best = None
    for _ in range(a.rounds):
        for _ in range(a.warmup):
            fwd()
        torch.cuda.synchronize()
        ts = []
        for _ in range(a.iters):
            t0 = time.perf_counter()
            fwd()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        med = statistics.median(ts)
        best = med if best is None else min(best, med)
    res = dict(kind=a.kind, repo=osp.basename(repo_dir),
               params_m=round(n_par / 1e6, 3), params_trainable_m=round(n_train / 1e6, 3),
               gflops=round(gflops, 3), latency_ms=round(best * 1e3, 3),
               fps=round(1.0 / best, 2), input='x'.join(str(x) for x in xs[0].shape),
               n_inputs=len(xs), device='RTX 5090', precision='fp32', batch=1)
    os.makedirs(osp.dirname(osp.abspath(a.json)), exist_ok=True)
    with open(a.json, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

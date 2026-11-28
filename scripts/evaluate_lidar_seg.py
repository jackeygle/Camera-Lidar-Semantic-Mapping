"""Point-level accuracy of the SalsaNext predictions (os1_cloud_node_salsanext) against the RELLIS 3D labels, per
RELLIS point-cloud split (the network was trained on pt_train.lst, so train scans show the leakage).

Run:  python3 -I scripts/evaluate_lidar_seg.py [--every 5] [--json out]
"""
import argparse
import json
import os

import numpy as np

import rellis as R

CLASS_IDS = [1, 3, 4, 5, 6, 8, 9, 10, 12, 15, 17, 18, 19, 23, 27, 31, 33, 34]
ap = argparse.ArgumentParser()
ap.add_argument("--every", type=int, default=5)
ap.add_argument("--json")
a = ap.parse_args()
lut = np.full(1 << 16, -1, np.int64)
for i, c in enumerate(CLASS_IDS):
    lut[c] = i
n = len(CLASS_IDS)
out = {}
for split in ["pt_train", "pt_val", "pt_test"]:
    lines = [ln.split()[0] for ln in open(os.path.join(R.DATA, "splits", f"{split}.lst")) if ln.strip()]
    cm = np.zeros((n, n), np.int64)
    for rel in lines[:: a.every]:
        seq, _, fname = rel.split("/")
        i = int(fname.split(".")[0])
        pred = np.fromfile(os.path.join(R.seq_dir(seq), "os1_cloud_node_salsanext", f"{i:06d}.label"), dtype=np.uint32)
        gt = lut[R.read_point_labels(seq, i)]
        pr = lut[pred.astype(np.int64)]
        r = np.linalg.norm(R.read_scan(seq, i)[:, :3], axis=1)
        m = (gt >= 0) & (pr >= 0) & (r >= 2) & (r <= 30)
        cm += np.bincount(gt[m] * n + pr[m], minlength=n * n).reshape(n, n)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1) - tp
    present = cm.sum(1) > 0
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    out[split] = {"acc": float(tp.sum() / cm.sum()), "miou": float(np.nanmean(iou[present]))}
    print(f"{split:8s}: point acc {out[split]['acc']:.3f}, mIoU {out[split]['miou']:.3f} ({len(lines[::a.every])} scans)")
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)

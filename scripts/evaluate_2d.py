"""2D accuracy of the HRNet predictions (pylon_camera_node_label_hrnet) against the human label images, separately for
the RELLIS image splits (the network was trained on train.lst, so train images show the leakage).
Also builds pylon_camera_node_label_hrnet_sub/: links to the predictions of only those frames that have a human label,
for the controlled comparison "same frames, network instead of human labels".

Run:  python3 -I scripts/evaluate_2d.py [--json out]
"""
import argparse
import json
import os

import cv2
import numpy as np

import rellis as R

CLASS_IDS = [1, 3, 4, 5, 6, 8, 9, 10, 12, 15, 17, 18, 19, 23, 27, 31, 33, 34]  # mapped classes (no void/sky)
ap = argparse.ArgumentParser()
ap.add_argument("--json")
ap.add_argument("--every", type=int, default=3, help="evaluate every n-th image of each split")
a = ap.parse_args()

# subset links
for seq in sorted(s for s in os.listdir(R.DATA) if s.isdigit()):
    pred_dir = os.path.join(R.seq_dir(seq), "pylon_camera_node_label_hrnet")
    sub = pred_dir + "_sub"
    os.makedirs(sub, exist_ok=True)
    for f in os.listdir(os.path.join(R.seq_dir(seq), "pylon_camera_node_label_id")):
        link = os.path.join(sub, f)
        if os.path.exists(os.path.join(pred_dir, f)) and not os.path.lexists(link):
            os.symlink(os.path.join("..", "pylon_camera_node_label_hrnet", f), link)

out = {}
idx = {c: i for i, c in enumerate(CLASS_IDS)}
lut = np.full(256, -1, np.int64)
for c, i in idx.items():
    lut[c] = i
n = len(CLASS_IDS)
for split in ["train", "val", "test"]:
    lines = [ln.split() for ln in open(os.path.join(R.DATA, "splits", f"{split}.lst")) if ln.strip()]
    cm = np.zeros((n, n), np.int64)
    used = 0
    for img_rel, lab_rel in lines[:: a.every]:
        pred = os.path.join(R.DATA, lab_rel.replace("pylon_camera_node_label_id", "pylon_camera_node_label_hrnet"))
        if not os.path.exists(pred):
            continue
        gt = lut[cv2.imread(os.path.join(R.DATA, lab_rel), cv2.IMREAD_UNCHANGED)]
        pr = lut[cv2.imread(pred, cv2.IMREAD_UNCHANGED)]
        m = (gt >= 0) & (pr >= 0)
        cm += np.bincount(gt[m] * n + pr[m], minlength=n * n).reshape(n, n)
        used += 1
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1) - tp
    present = cm.sum(1) > 0
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    out[split] = {"images": used, "acc": float(tp.sum() / max(cm.sum(), 1)), "miou": float(np.nanmean(iou[present])),
                  "iou": {R.NAMES[c]: (None if np.isnan(iou[i]) else float(iou[i])) for c, i in idx.items()}}
    print(f"{split:5s}: {used} images, pixel acc {out[split]['acc']:.3f}, mIoU {out[split]['miou']:.3f}")
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)

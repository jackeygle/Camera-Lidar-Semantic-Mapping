"""Sanity check of the FinnWoodlands val score: per-image agreement of a model with the labels, split by train / val,
and a montage image | label | prediction of val frames. Run (GPU):  python3 scripts/check_finn_val.py <kind> <ckpt> <out.png>"""
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import seg_models

kind, ckpt, out = sys.argv[1:4]
model = seg_models.build(kind)
s = torch.load(ckpt, map_location="cpu", weights_only=False)
model.load_state_dict(s.get("model", s))
model = model.cuda().eval()
mean, std = np.array(model.mean, np.float32), np.array(model.std, np.float32)
COL = np.array([[0, 0, 0], [120, 80, 40], [0, 160, 0], [60, 40, 20], [255, 120, 0], [255, 170, 210], [0, 255, 0],
                [255, 0, 90], [255, 0, 0], [170, 220, 255]], np.uint8)
rows = [ln.split() for ln in open("../data/segdata/lists/finnwoodlands_test.txt") if ln.strip()]
acc = {"train": [], "val": []}
panels = []
for n, (img_p, lab_p) in enumerate(rows):
    split = "val" if "/rgb/val/" in img_p else "train"
    img = cv2.imread(img_p)[:, :, ::-1]
    gt = cv2.imread(lab_p, cv2.IMREAD_UNCHANGED)
    x = torch.from_numpy(((img.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1).copy())[None].cuda()
    with torch.no_grad():
        logit = model.logits(x)
    pred = F.interpolate(logit, size=gt.shape, mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy() + 1
    m = gt > 0
    acc[split].append(float((pred[m] == gt[m]).mean()))
    if split == "val" and len(panels) < 3 and n % 12 == 0:
        panels.append(np.hstack([img, COL[gt], COL[pred]]))
for k, v in acc.items():
    v = np.array(v)
    print(k, len(v), "pixel agreement mean %.3f min %.3f p10 %.3f p50 %.3f" % (v.mean(), v.min(), np.percentile(v, 10), np.median(v)))
t = np.array(acc["train"])
print("train images in order, mean of each block of 25:", np.round([t[i:i + 25].mean() for i in range(0, 250, 25)], 2).tolist())
cv2.imwrite(out, cv2.resize(np.vstack(panels), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)[:, :, ::-1])

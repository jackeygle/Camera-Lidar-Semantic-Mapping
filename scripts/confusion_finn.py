"""What a model predicts for each FinnWoodlands class (share of the class's pixels per predicted class), plus example
overlays. Run (GPU):  python3 scripts/confusion_finn.py <kind> <ckpt> <out prefix>"""
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import seg_models
from prepare_seg_data import NAMES

kind, ckpt, out = sys.argv[1:4]
model = seg_models.build(kind)
s = torch.load(ckpt, map_location="cpu", weights_only=False)
model.load_state_dict(s.get("model", s))
model = model.cuda().eval()
mean, std = np.array(model.mean, np.float32), np.array(model.std, np.float32)
rows = [ln.split() for ln in open("../data/segdata/lists/finnwoodlands_test.txt") if ln.strip()]
cm = np.zeros((10, 9), np.int64)
COL = np.array([[120, 80, 40], [0, 160, 0], [60, 40, 20], [255, 120, 0], [255, 170, 210], [0, 255, 0], [255, 0, 90],
                [255, 0, 0], [170, 220, 255]], np.uint8)
best = []
for img_p, lab_p in rows:
    img = cv2.imread(img_p)[:, :, ::-1]
    gt = cv2.imread(lab_p, cv2.IMREAD_UNCHANGED)
    x = torch.from_numpy(((img.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1).copy())[None].cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        logit = model.logits(x)
    pred = F.interpolate(logit.float(), size=gt.shape, mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
    cm += np.bincount(gt.ravel().astype(np.int64) * 9 + pred.ravel(), minlength=90).reshape(10, 9)
    best.append(((gt == 4).sum(), img, pred, gt))
for c in (1, 4, 6, 7):
    share = cm[c] / max(cm[c].sum(), 1)
    print(f"GT {NAMES[c]:9s}", " ".join(f"{NAMES[i + 1]} {v:.2f}" for i, v in sorted(enumerate(share), key=lambda t: -t[1])[:5]))
best.sort(key=lambda t: -t[0])
panels = []
for _, img, pred, gt in best[:3]:
    over = (0.45 * img + 0.55 * COL[pred]).astype(np.uint8)
    lake = cv2.cvtColor(((gt == 4) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    panels.append(np.hstack([img, over, lake]))
cv2.imwrite(out + ".png", cv2.resize(np.vstack(panels), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)[:, :, ::-1])

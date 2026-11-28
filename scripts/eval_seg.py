"""Evaluate a 9-class model (or the original 19-class RELLIS HRNet, --kind hrnet_rellis) on the unified test lists.

Inference: resize so the short side is --short px, predict, upsample scores to the label resolution. Metrics per list:
pixel accuracy and mIoU over the 9 unified classes (classes absent from the list's GT are left out of the mean), and
over the 4 navigation groups (ground = ground/grass/mud, vegetation = bush/tree, water, obstacle = static/dynamic;
sky ignored). Also mean GPU time per image.

--preprocess: test-time photometric normalisation applied to the (resized) RGB image before the model, several
variants per run (results keyed by variant): none; wb = grey-world white balance (scale each channel to the image's
mean grey); clahe = contrast-limited adaptive histogram equalisation of the L channel in Lab (clip 2.0, 8x8 tiles;
colours unchanged); wb+clahe.

Run (GPU):  python3 scripts/eval_seg.py --kind mask2former --ckpt runs/T2/final.pt --json out.json
            python3 scripts/eval_seg.py --kind hrnet_rellis --json out.json
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import seg_models
from prepare_seg_data import NAMES, RELLIS, lut_from

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping"
LISTS = os.path.join(ROOT, "data/segdata/lists")
GROUP = np.array([0, 0, 0, 2, 1, 1, 3, 3, -1])  # unified class 0..8 -> group (ground, vegetation, water, obstacle)
GROUP_NAMES = ["ground", "vegetation", "water", "obstacle"]


class OriginalHRNet(torch.nn.Module):
    """The RELLIS-trained 19-output HRNet; scores folded into the 9 unified classes."""
    mean, std = seg_models.HRNet.mean, seg_models.HRNet.std

    def __init__(self):
        super().__init__()
        import segment_images

        self.net = segment_images.build_model()
        to_unified = lut_from(RELLIS)
        self.fold = torch.zeros(19, 9)
        for o, rid in enumerate(segment_images.OUT2ID):
            u = int(to_unified[rid])
            if u > 0:
                self.fold[o, u - 1] = 1.0

    def logits(self, x):
        p = F.interpolate(self.net(x)[-1], size=x.shape[-2:], mode="bilinear", align_corners=True).softmax(1)
        return torch.einsum("bohw,oc->bchw", p, self.fold.to(p.device))


CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess(rgb, mode):
    """uint8 RGB -> uint8 RGB after the named photometric normalisation."""
    out = rgb
    if "wb" in mode:
        f = out.reshape(-1, 3).astype(np.float32).mean(0)
        out = np.clip(out.astype(np.float32) * (f.mean() / np.maximum(f, 1e-3)), 0, 255).astype(np.uint8)
    if "clahe" in mode:
        lab = cv2.cvtColor(np.ascontiguousarray(out), cv2.COLOR_RGB2LAB)
        lab[..., 0] = CLAHE.apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out


def confusion(gt, pred, n):
    m = gt >= 0
    return np.bincount(gt[m] * n + pred[m], minlength=n * n).reshape(n, n)


def summarise(cm, names):
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1) - tp
    present = cm.sum(1) > 0
    iou = np.where(den > 0, tp / np.maximum(den, 1), np.nan)
    return {"acc": float(tp.sum() / max(cm.sum(), 1)), "miou": float(np.nanmean(iou[present])),
            "iou": {n: (float(iou[i]) if present[i] else None) for i, n in enumerate(names)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--lists", nargs="+", default=["rellis_val", "rellis_test", "rugd_test", "goose_test"])
    ap.add_argument("--short", type=int, default=720)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--preprocess", nargs="+", default=["none"], choices=["none", "wb", "clahe", "wb+clahe"])
    ap.add_argument("--json")
    a = ap.parse_args()
    dev = torch.device("cuda")
    if a.kind == "hrnet_rellis":
        model = OriginalHRNet()
    elif a.kind == "ensemble":  # --ckpt kind:path,kind:path
        model = seg_models.Ensemble([m.split(":", 1) for m in a.ckpt.split(",")])
    else:
        model = seg_models.build(a.kind)
        state = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("model", state))
    model = model.to(dev).eval()
    mean, std = np.array(model.mean, np.float32), np.array(model.std, np.float32)
    all_res = {}
    for mode in a.preprocess:
      res = all_res.setdefault(mode, {})
      for name in a.lists:
        rows = [ln.split() for ln in open(os.path.join(LISTS, f"{name}.txt")) if ln.strip()]
        if a.limit:
            rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
        cm9, cm4, times = np.zeros((9, 9), np.int64), np.zeros((4, 4), np.int64), []
        for img_path, lab_path in rows:
            img = cv2.imread(img_path)[:, :, ::-1]
            gt = cv2.imread(lab_path, cv2.IMREAD_UNCHANGED).astype(np.int64) - 1  # -1 ignore
            s = a.short / min(img.shape[:2])
            small = cv2.resize(img, (int(round(img.shape[1] * s)), int(round(img.shape[0] * s))),
                               interpolation=cv2.INTER_AREA)
            small = preprocess(small, mode)
            x = torch.from_numpy(((small.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1).copy())[None]
            torch.cuda.synchronize()
            t0 = time.time()
            amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.no_grad(), torch.autocast("cuda", dtype=amp):
                logit = model.logits(x.to(dev))
            pred = F.interpolate(logit.float(), size=gt.shape, mode="bilinear", align_corners=False)[0].argmax(0)
            pred = pred.cpu().numpy()
            torch.cuda.synchronize()
            times.append(time.time() - t0)
            cm9 += confusion(gt.ravel(), pred.ravel(), 9)
            g, p = GROUP[np.maximum(gt, 0)], GROUP[pred]
            g[gt < 0] = -1
            keep = (g >= 0) & (p >= 0)
            cm4 += confusion(g[keep], p[keep], 4)
        r9, r4 = summarise(cm9, NAMES[1:]), summarise(cm4, GROUP_NAMES)
        res[name] = {"images": len(rows), "class9": r9, "group4": r4, "ms_per_image": 1000 * float(np.mean(times[3:]))}
        print(f"{mode:9s} {name:12s} {len(rows):5d} imgs  9-class acc {r9['acc']:.3f} mIoU {r9['miou']:.3f} | 4-group acc "
              f"{r4['acc']:.3f} mIoU {r4['miou']:.3f} | {res[name]['ms_per_image']:.0f} ms", flush=True)
    if a.json:
        json.dump({"kind": a.kind, "ckpt": a.ckpt, "short": a.short, "results": all_res.get("none", res),
                   "by_preprocess": all_res}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

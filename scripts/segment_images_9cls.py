"""Label RELLIS camera images with a 9-class model (seg_models / train_seg.py) for the mapping pipeline.

The mapper expects RELLIS class ids, so each unified class is written as one representative RELLIS id:
ground -> dirt (1), grass -> 3, mud -> 33, water -> 6, bush -> 19, tree -> 4, obstacle -> object (9),
dynamic -> person (17), sky -> 7. Fine-class scores against the RELLIS GT are therefore meaningless for these
labels; compare the 4 navigation groups.

Writes data/rellis/<seq>/pylon_camera_node_label_<tag>/frameNNNNNN-<stamp>.png for frames first..last.
Run (GPU):  python3 scripts/segment_images_9cls.py <seq> --kind segformer_b2 --ckpt runs/S_b2_kd/final.pt \
                --tag s_b2_kd [--first I --last I] [--short 720]
"""
import argparse
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import seg_models

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping"
TO_RELLIS = np.array([1, 3, 33, 6, 19, 4, 9, 17, 7], np.uint8)  # unified class 1..9 (index 0..8) -> RELLIS id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--kind", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=10 ** 9)
    ap.add_argument("--short", type=int, default=720)
    a = ap.parse_args()
    dev = torch.device("cuda")
    model = seg_models.build(a.kind)
    state = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state))
    model = model.to(dev).eval()
    mean, std = np.array(model.mean, np.float32), np.array(model.std, np.float32)
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    src = os.path.join(ROOT, "data/rellis", a.seq, "pylon_camera_node")
    dst = os.path.join(ROOT, "data/rellis", a.seq, f"pylon_camera_node_label_{a.tag}")
    os.makedirs(dst, exist_ok=True)
    names = sorted(f for f in os.listdir(src) if f.endswith(".jpg") and a.first <= int(f[5:11]) <= a.last)
    t0 = time.time()
    for n in names:
        img = cv2.imread(os.path.join(src, n))[:, :, ::-1]
        s = a.short / min(img.shape[:2])
        small = cv2.resize(img, (int(round(img.shape[1] * s)), int(round(img.shape[0] * s))),
                           interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(((small.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1).copy())[None]
        with torch.no_grad(), torch.autocast("cuda", dtype=amp):
            logit = model.logits(x.to(dev))
        pred = F.interpolate(logit.float(), size=img.shape[:2], mode="bilinear", align_corners=False)[0].argmax(0)
        cv2.imwrite(os.path.join(dst, n[:-4] + ".png"), TO_RELLIS[pred.cpu().numpy()])
    print(f"{a.seq}: {len(names)} images in {time.time() - t0:.0f} s -> {dst}")


if __name__ == "__main__":
    main()

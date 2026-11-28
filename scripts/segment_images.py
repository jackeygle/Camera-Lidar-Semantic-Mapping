"""Step 8: 2D semantic segmentation of RELLIS-3D camera images with the RELLIS-trained HRNet+OCR released with the
dataset (third_party/RELLIS-3D/benchmarks, weights data/models/hrnet_ocr_rellis/best.pth).

Writes <seq>/pylon_camera_node_label_hrnet/frameNNNNNN-<stamp>.png (RELLIS class ids, same naming as the human
labels) for every camera image of the sequence, so build_semantic_map can use --labels pylon_camera_node_label_hrnet.

The model has 19 outputs. Its training merged void and dirt into output 0, which is written as 0 (void, ignored by
the mapper); the dataset code's own inverse mapping is not used because it maps grass to the unused id 30.
Caveat: RELLIS image splits are random frames from all sequences, so the network saw frames of every sequence
(or their 0.1 s neighbours) in training; its accuracy here is optimistic.

Run (GPU):  python3 scripts/segment_images.py <seq> [--batch 4]
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping"
HRNET = os.path.join(ROOT, "third_party/RELLIS-3D/benchmarks/HRNet-Semantic-Segmentation-HRNet-OCR")
CFG = os.path.join(HRNET, "experiments/rellis/seg_hrnet_ocr_w48_train_512x1024_sgd_lr1e-2_wd5e-4_bs_12_epoch484.yaml")
WEIGHTS = os.path.join(ROOT, "data/models/hrnet_ocr_rellis/best.pth")
# network output index -> RELLIS class id (lib/datasets/rellis.py label_mapping, inverted by hand)
OUT2ID = np.array([0, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 17, 18, 19, 23, 27, 31, 33, 34], np.uint8)
MEAN = np.array([0.54218053, 0.64250553, 0.56620195], np.float32)  # lib/datasets/rellis.py (RGB)
STD = np.array([0.54218052, 0.64250552, 0.56620194], np.float32)


def build_model():
    if not hasattr(np, "int"):  # the 2020 HRNet code uses np.int, removed in numpy 2
        np.int = int
    sys.path.insert(0, os.path.join(HRNET, "lib"))
    from config import config  # noqa: E402  (HRNet's yacs config)
    from models import seg_hrnet_ocr  # noqa: E402

    config.defrost()
    config.merge_from_file(CFG)
    config.MODEL.PRETRAINED = ""
    config.freeze()
    model = seg_hrnet_ocr.get_seg_model(config)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    state = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"missing weights: {missing[:5]} ... ({len(missing)})")
    print(f"loaded {WEIGHTS}; ignored {len(unexpected)} unexpected keys (loss weights)")
    return model


def to_tensor(bgr):
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (testing)")
    a = ap.parse_args()

    src = os.path.join(ROOT, "data/rellis", a.seq, "pylon_camera_node")
    dst = os.path.join(ROOT, "data/rellis", a.seq, "pylon_camera_node_label_hrnet")
    os.makedirs(dst, exist_ok=True)
    names = sorted(f for f in os.listdir(src) if f.endswith(".jpg"))
    names = [n for n in names if not os.path.exists(os.path.join(dst, n[:-4] + ".png"))]
    if a.limit:
        names = names[: a.limit]
    print(f"seq {a.seq}: {len(names)} images to segment")

    dev = torch.device("cuda")
    model = build_model().to(dev).eval()
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in range(0, len(names), a.batch):
            chunk = names[b:b + a.batch]
            imgs = [cv2.imread(os.path.join(src, n)) for n in chunk]
            x = torch.stack([to_tensor(im) for im in imgs]).to(dev)
            out = model(x)[-1]  # [aux, main]; main head
            out = F.interpolate(out.float(), size=x.shape[-2:], mode="bilinear", align_corners=True)
            pred = out.argmax(1).cpu().numpy().astype(np.uint8)
            for n, p in zip(chunk, pred):
                cv2.imwrite(os.path.join(dst, n[:-4] + ".png"), OUT2ID[p])
            if b % (50 * a.batch) == 0:
                print(f"  {b + len(chunk)} / {len(names)}  {time.time() - t0:.0f} s", flush=True)
    print(f"done {len(names)} images in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

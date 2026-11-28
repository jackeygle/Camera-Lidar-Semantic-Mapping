"""Zero-shot test of large general-purpose segmentation models as teacher candidates: ADE20K-trained models (never
trained on RELLIS) whose 150 classes are mapped to the 4 navigation groups, against the RELLIS human labels on
sequence 00001, which neither the RELLIS-trained HRNet nor these models were trained on. HRNet is scored on the same
images for reference.

ADE20K -> groups by class name (others ignored): ground (floor, road, grass, sidewalk, earth, field, sand, path,
dirt track, land, ...), vegetation (tree, plant, flower, palm), water (water, sea, river, lake, pool, waterfall),
obstacle (person, car, fence, rock, building, wall, pole, ...). Sky and unmapped classes are ignored.

Run (GPU):  python3 scripts/zero_shot_teachers.py [--every 5] [--short-side 720] [--json out]
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import rellis as R

MODELS = ["facebook/mask2former-swin-large-ade-semantic", "shi-labs/oneformer_ade20k_swin_large",
          "nvidia/segformer-b5-finetuned-ade-640-640"]
GROUP_WORDS = {
    1: ["floor", "road", "grass", "sidewalk", "earth", "field", "sand", "path", "runway", "dirt track", "land",
        "rug", "step", "stairs", "stairway"],
    2: ["tree", "plant", "flower", "palm"],
    3: ["water", "sea", "river", "lake", "pool", "swimming pool", "waterfall", "fountain"],
    4: ["person", "car", "fence", "rock", "building", "wall", "house", "pole", "railing", "signboard", "box", "bench",
        "column", "truck", "bus", "van", "bicycle", "streetlight", "barrel", "minibike", "animal", "bannister",
        "tent", "hovel", "tower", "skyscraper", "boat", "bridge", "pier", "sculpture", "traffic light", "ashcan",
        "base", "chair", "table", "bag", "basket", "pot", "vase", "flag", "awning", "canopy", "booth"],
}


def label_to_group(id2label):
    lut = np.zeros(len(id2label), np.uint8)
    for i, name in id2label.items():
        names = [n.strip() for n in name.replace(";", ",").split(",")]
        for g, words in GROUP_WORDS.items():
            if any(n in words for n in names):
                lut[int(i)] = g
    return lut


def load(model_id, dev):
    from transformers import (AutoImageProcessor, Mask2FormerForUniversalSegmentation, OneFormerForUniversalSegmentation,
                              OneFormerProcessor, SegformerForSemanticSegmentation)

    if "oneformer" in model_id:
        proc = OneFormerProcessor.from_pretrained(model_id)
        model = OneFormerForUniversalSegmentation.from_pretrained(model_id)
    elif "mask2former" in model_id:
        proc = AutoImageProcessor.from_pretrained(model_id)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(model_id)
    else:
        proc = AutoImageProcessor.from_pretrained(model_id)
        model = SegformerForSemanticSegmentation.from_pretrained(model_id)
    return proc, model.to(dev).eval()


def predict(model_id, proc, model, rgb, short_side, dev):
    h, w = rgb.shape[:2]
    s = short_side / min(h, w)
    small = cv2.resize(rgb, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    if "oneformer" in model_id:
        inputs = proc(images=small, task_inputs=["semantic"], return_tensors="pt", do_resize=False)
    else:
        inputs = proc(images=small, return_tensors="pt", do_resize=False)
    inputs = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = model(**inputs)
    if "segformer" in model_id:
        logits = out.logits.float()
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
    seg = proc.post_process_semantic_segmentation(out, target_sizes=[(h, w)])[0]
    return seg.cpu().numpy()


def scores(cm):
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1) - tp
    iou = np.where(den > 0, tp / np.maximum(den, 1), np.nan)
    return {"acc": float(tp.sum() / cm.sum()), "miou": float(np.nanmean(iou)),
            "iou": [None if np.isnan(x) else float(x) for x in iou]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00001")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--short-side", type=int, default=720)
    ap.add_argument("--json")
    a = ap.parse_args()
    dev = torch.device("cuda")
    gt_files = R.image_files(a.seq, "pylon_camera_node_label_id")
    imgs = R.image_files(a.seq, "pylon_camera_node")
    hr = R.image_files(a.seq, "pylon_camera_node_label_hrnet")
    frames = sorted(gt_files)[:: a.every]
    results = {}

    # HRNet reference (RELLIS-trained; RELLIS ids -> groups)
    cm = np.zeros((4, 4), np.int64)
    for i in frames:
        g = R.GROUP_OF[cv2.imread(gt_files[i], cv2.IMREAD_UNCHANGED)].astype(np.int64)
        p = R.GROUP_OF[cv2.imread(hr[i], cv2.IMREAD_UNCHANGED)].astype(np.int64)
        m = (g > 0) & (p > 0)
        cm += np.bincount((g[m] - 1) * 4 + p[m] - 1, minlength=16).reshape(4, 4)
    results["hrnet_ocr_rellis"] = scores(cm)
    print(f"{'HRNet+OCR (trained on RELLIS)':48s} acc {results['hrnet_ocr_rellis']['acc']:.3f} "
          f"mIoU {results['hrnet_ocr_rellis']['miou']:.3f}", flush=True)

    for model_id in MODELS:
        proc, model = load(model_id, dev)
        lut = label_to_group(model.config.id2label)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        cm = np.zeros((4, 4), np.int64)
        t = []
        for k, i in enumerate(frames):
            rgb = cv2.imread(imgs[i])[:, :, ::-1].copy()
            torch.cuda.synchronize()
            t0 = time.time()
            pred = predict(model_id, proc, model, rgb, a.short_side, dev)
            torch.cuda.synchronize()
            if k > 2:
                t.append(time.time() - t0)
            g = R.GROUP_OF[cv2.imread(gt_files[i], cv2.IMREAD_UNCHANGED)].astype(np.int64)
            p = lut[pred].astype(np.int64)
            m = (g > 0) & (p > 0)
            cm += np.bincount((g[m] - 1) * 4 + p[m] - 1, minlength=16).reshape(4, 4)
        r = scores(cm)
        r.update({"params_M": n_params, "sec_per_image": float(np.mean(t)), "short_side": a.short_side})
        results[model_id] = r
        print(f"{model_id:48s} acc {r['acc']:.3f} mIoU {r['miou']:.3f}  params {n_params:.0f} M  "
              f"{1000 * r['sec_per_image']:.0f} ms/image", flush=True)
        del model
        torch.cuda.empty_cache()
    print("groups:", R.GROUP_NAMES[1:], "frames:", len(frames))
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

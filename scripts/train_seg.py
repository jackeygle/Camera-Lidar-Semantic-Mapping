"""Train a 9-class segmentation model (scripts/seg_models.py) on the unified lists from prepare_seg_data.py.

Augmentation: resize to a random short side (--short-min..--short-max), random crop (--crop, padded with ignore),
horizontal flip, colour jitter (brightness/contrast/saturation/hue, applied to all models so the comparison is fair;
the GOOSE test set has a very different colour cast). AdamW, linear warm-up then polynomial decay, bf16 autocast
(fp16 with loss scaling on GPUs without bf16).

Resumable: runs/<name>/last.pt is written every --ckpt-every iterations and when --max-minutes is reached, so the
training can be split over several time-limited jobs (rerun the same command). runs/<name>/done marks completion.

Distillation (--teachers kind:checkpoint ...): frozen teachers see the same augmented crop; loss = cross entropy on
the human labels (where present) + kd_weight * T^2 * KL(teacher || student) at temperature T over every valid pixel.
--unlabelled lists add images without labels (label path "none"), which only get the distillation term.

Run (GPU):  python3 scripts/train_seg.py --name T2_m2f_RR --kind mask2former --train rellis_train rugd_train
            python3 scripts/train_seg.py --name S_b1_kd --kind segformer_b1 --train rellis_train rugd_train \
                --unlabelled rellis_unlab_train --teachers dinov2:runs/T3_dino_RR/final.pt \
                mask2former:runs/T2_m2f_RR/final.pt
"""
import argparse
import os
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import seg_models

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping"
LISTS = os.path.join(ROOT, "data/segdata/lists")
cv2.setNumThreads(1)


class SegList(Dataset):
    def __init__(self, names, mean, std, a):
        self.rows = [ln.split() for n in names for ln in open(os.path.join(LISTS, f"{n}.txt")) if ln.strip()]
        self.mean, self.std, self.a = np.array(mean, np.float32), np.array(std, np.float32), a

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img_path, lab_path = self.rows[i]
        img = cv2.imread(img_path)[:, :, ::-1]
        if lab_path == "none":  # unlabelled image (distillation only)
            lab = np.full(img.shape[:2], 255, np.int64)
        else:
            lab = cv2.imread(lab_path, cv2.IMREAD_UNCHANGED).astype(np.int64) - 1  # 0 ignore -> -1
            lab[lab < 0] = 255
        valid = np.ones(img.shape[:2], np.uint8)
        a = self.a
        s = random.uniform(a.short_min, a.short_max) / min(img.shape[:2])
        h, w = int(round(img.shape[0] * s)), int(round(img.shape[1] * s))
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        lab = cv2.resize(lab.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int64)
        valid = np.ones((h, w), np.uint8)
        c = a.crop
        ph, pw = max(0, c - h), max(0, c - w)
        if ph or pw:
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            lab = np.pad(lab, ((0, ph), (0, pw)), constant_values=255)
            valid = np.pad(valid, ((0, ph), (0, pw)))
        y0, x0 = random.randint(0, img.shape[0] - c), random.randint(0, img.shape[1] - c)
        img, lab = img[y0:y0 + c, x0:x0 + c], lab[y0:y0 + c, x0:x0 + c]
        valid = valid[y0:y0 + c, x0:x0 + c]
        if random.random() < 0.5:
            img, lab, valid = img[:, ::-1], lab[:, ::-1], valid[:, ::-1]
        img = img.astype(np.float32) / 255.0
        if a.jitter:  # brightness, contrast, saturation, hue
            img = img * random.uniform(0.7, 1.3)
            img = (img - img.mean()) * random.uniform(0.7, 1.3) + img.mean()
            grey = img.mean(2, keepdims=True)
            img = grey + (img - grey) * random.uniform(0.7, 1.3)
            hsv = cv2.cvtColor(np.clip(img, 0, 1), cv2.COLOR_RGB2HSV)
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-10, 10)) % 360
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        img = (np.clip(img, 0, 1) - self.mean) / self.std
        return (torch.from_numpy(img.transpose(2, 0, 1).copy()), torch.from_numpy(np.ascontiguousarray(lab)),
                torch.from_numpy(np.ascontiguousarray(valid)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--kind", required=True, choices=list(seg_models.SEGFORMER_IDS) + ["mask2former", "dinov2", "hrnet"])
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--unlabelled", nargs="*", default=[])
    ap.add_argument("--teachers", nargs="*", default=[], help="kind:checkpoint of frozen distillation teachers")
    ap.add_argument("--kd-weight", type=float, default=1.0)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--short-min", type=int, default=360)
    ap.add_argument("--short-max", type=int, default=1000)
    ap.add_argument("--jitter", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--max-minutes", type=float, default=1e9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cudnn", type=int, default=0, help="1: bypass cuDNN (V100 training fails in it otherwise)")
    a = ap.parse_args()

    out = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "done")):
        print("already done")
        return
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    model = seg_models.build(a.kind).to(dev)
    opt = torch.optim.AdamW(model.param_groups(a.lr), weight_decay=a.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    it = 0
    ckpt = os.path.join(out, "last.pt")
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        it = s["iter"]
        print(f"resumed at iteration {it}")
    with open(os.path.join(out, "args.txt"), "w") as f:
        f.write(" ".join(f"--{k.replace('_', '-')} {v}" for k, v in vars(a).items()) + "\n")

    teacher = None
    if a.teachers:
        teacher = seg_models.Ensemble([t.split(":", 1) for t in a.teachers]).to(dev)
        assert tuple(teacher.mean) == tuple(model.mean), "teacher and student must share input normalisation"
    ds = SegList(a.train + a.unlabelled, model.mean, model.std, a)
    print(f"{a.name}: {a.kind}, {len(ds)} training images from {a.train}, {a.iters} iterations, batch {a.batch}")
    loader = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                        persistent_workers=True, pin_memory=True,
                        worker_init_fn=lambda w: random.seed(a.seed * 1000 + it + w))

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "iter": it}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    if a.no_cudnn:
        torch.backends.cudnn.enabled = False
    bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not bf16)
    model.train()
    t0, t_log, losses = time.time(), time.time(), []
    while it < a.iters:
        for x, y, valid in loader:
            if it >= a.iters:
                break
            f = (it + 1) / a.warmup if it < a.warmup else (1 - (it - a.warmup) / (a.iters - a.warmup)) ** 0.9
            for g, lr0 in zip(opt.param_groups, base_lrs):
                g["lr"] = lr0 * f
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype):
                if teacher is None:
                    loss = model.loss(x, y)
                else:
                    q = teacher.probs(x, a.kd_temp)
                    s = model.logits(x).float()
                    ce = torch.nn.functional.cross_entropy(s, y, ignore_index=255) if (y != 255).any() else s.sum() * 0
                    kl = (q * (torch.log(q.clamp_min(1e-8)) - torch.log_softmax(s / a.kd_temp, 1))).sum(1)
                    v = valid.to(dev).float()
                    loss = ce + a.kd_weight * a.kd_temp ** 2 * (kl * v).sum() / v.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss))
            it += 1
            if it % 100 == 0:
                print(f"iter {it}  loss {np.mean(losses):.4f}  lr {opt.param_groups[-1]['lr']:.2e}  "
                      f"{(time.time() - t_log) / 100:.2f} s/iter", flush=True)
                losses, t_log = [], time.time()
            if it % a.ckpt_every == 0:
                save()
            if (time.time() - t0) / 60 > a.max_minutes:
                save()
                print(f"time budget reached at iteration {it}; rerun to resume")
                return
    save()
    torch.save(model.state_dict(), os.path.join(out, "final.pt"))
    open(os.path.join(out, "done"), "w").write(f"{it}\n")
    print("done")


if __name__ == "__main__":
    main()

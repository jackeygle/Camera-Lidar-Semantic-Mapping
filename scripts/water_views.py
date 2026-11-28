"""Does a ground cell's camera appearance change with viewpoint more on water than on ordinary ground?

stats <seq> <costmap.bin> <heights.npz or -> <first> <last> <out.npz>
    Every 2nd frame: project each known ground cell (centre, cm-level height where available) into the image at 3-25 m;
    drop cells behind the frame's nearest lidar surface (coarse z-buffer, 0.5 m + 10 %). Colour = Lab of the image at 1/4
    size. L is divided by the median L of the frame's visible cells (exposure). Per cell: views, mean and std of L, a, b,
    and mean L when seen near (< 8 m) and far (> 12 m).
eval <out.json> <seq costmap stats [pred costmap]>...
    AUC of each feature, GT water cells against other cells seen in >= 8 views, then within predicted water cells
    (correct against false), and per predicted region (region median).
"""
import json
import os
import sys

import cv2
import numpy as np
from scipy import ndimage

import rellis as R
from eval_costmap import read_costmap
from water_flat import gt_grid

SCALE = 4


def load_calib(seq):
    rows = [list(map(float, ln.split())) for ln in open(os.path.join(R.seq_dir(seq), "rsm_calib.txt")) if ln.strip()]
    return np.array(rows[0]), np.array(rows[1]), np.array(rows[2:6])


def project(pc, K, D):
    """Camera-frame points -> pixels (plumb_bob), valid only in front of the camera."""
    x, y = pc[:, 0] / pc[:, 2], pc[:, 1] / pc[:, 2]
    r2 = x * x + y * y
    k1, k2, p1, p2, k3 = D[:5]
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return K[0] * xd + K[2], K[1] * yd + K[3]


def stats(seq, cost, heights, first, last, out):
    g = read_costmap(cost)
    nx, ny, res = g["nx"], g["ny"], g["res"]
    z = g["ground_z"].astype(np.float64)
    if heights != "-":
        h = np.load(heights)
        z = np.where(h["n"] >= 5, h["mean"], z)
    ii, jj = np.nonzero((g["cost"] != -1) & np.isfinite(z))
    world = np.stack([(g["kx0"] + ii + 0.5) * res, (g["ky0"] + jj + 0.5) * res, z[ii, jj]], 1)
    K, D, T = load_calib(seq)
    poses = R.read_poses(seq)
    d = os.path.join(R.seq_dir(seq), "pylon_camera_node")
    images = {int(f[5:11]): os.path.join(d, f) for f in os.listdir(d) if f.startswith("frame")}
    m = len(world)
    n, s, q = np.zeros(m), np.zeros((m, 3)), np.zeros((m, 3))
    near_n, near_s, far_n, far_s = np.zeros(m), np.zeros(m), np.zeros(m), np.zeros(m)
    W, H = 1920, 1200
    last = min(last, len(poses) - 1)
    for i in range(first, last + 1, 2):
        if i not in images:
            continue
        P = poses[i]
        cand = np.flatnonzero(np.sum((world[:, :2] - P[:2, 3]) ** 2, 1) < 26 ** 2)
        lid = (world[cand] - P[:3, 3]) @ P[:3, :3]
        pc = lid @ T[:3, :3].T + T[:3, 3]
        rng = np.linalg.norm(pc, axis=1)
        keep = (pc[:, 2] > 1) & (rng >= 3) & (rng <= 25)
        cand, pc, rng = cand[keep], pc[keep], rng[keep]
        u, v = project(pc, K, D)
        keep = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        cand, pc, rng, u, v = cand[keep], pc[keep], rng[keep], u[keep], v[keep]
        if len(cand) < 100:
            continue
        # visibility against the scan
        pts = R.read_scan(seq, i)[:, :3].astype(np.float64)
        pts = pts[np.sum(pts ** 2, 1) > 4]
        sc = pts @ T[:3, :3].T + T[:3, 3]
        sc = sc[sc[:, 2] > 1]
        su, sv = project(sc, K, D)
        ok = (su >= 0) & (su < W) & (sv >= 0) & (sv < H)
        zb = np.full((H // 16 + 1, W // 16 + 1), np.inf)
        np.minimum.at(zb, ((sv[ok] / 16).astype(int), (su[ok] / 16).astype(int)), sc[ok, 2])
        zmin = ndimage.minimum_filter(zb, size=3)
        vis = pc[:, 2] <= zmin[(v / 16).astype(int), (u / 16).astype(int)] + 0.5 + 0.1 * pc[:, 2]
        cand, rng, u, v = cand[vis], rng[vis], u[vis], v[vis]
        if len(cand) < 100:
            continue
        small = cv2.resize(cv2.imread(images[i]), (W // SCALE, H // SCALE), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float64)
        c = lab[(v / SCALE).astype(int), (u / SCALE).astype(int)]
        c[:, 0] /= max(np.median(c[:, 0]), 1.0)
        c[:, 1:] -= 128
        n[cand] += 1
        s[cand] += c
        q[cand] += c * c
        a, b = rng < 8, rng > 12
        near_n[cand[a]] += 1
        near_s[cand[a]] += c[a, 0]
        far_n[cand[b]] += 1
        far_s[cand[b]] += c[b, 0]
    f = {"n": n, "ii": ii, "jj": jj}
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n[:, None]
        var = np.maximum(q / n[:, None] - mean ** 2, 0)
        f.update(l_mean=mean[:, 0], a_mean=mean[:, 1], b_mean=mean[:, 2], l_std=np.sqrt(var[:, 0]),
                 ab_std=np.sqrt(var[:, 1] + var[:, 2]), l_near=near_s / near_n, l_far=far_s / far_n)
    np.savez_compressed(out, **{k: np.asarray(v, np.float32 if v.dtype == float else None) for k, v in f.items()})
    print(seq, "cells", m, "seen in 8+ views", int((n >= 8).sum()))


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 5 or len(neg) < 5:
        return None
    r = (np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1.0)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate(out, items):
    res, reg = {}, []
    names = ["l_std", "ab_std", "far-near", "|far-near|", "l_mean", "a_mean", "b_mean"]
    pool = {k: [[], []] for k in names}
    pred_pool = {k: [[], []] for k in names}
    for it in items:
        seq, cost, st_path = it[:3]
        g = read_costmap(cost)
        st = np.load(st_path)
        grid = lambda v: (lambda o: (o.__setitem__((st["ii"], st["jj"]), v), o)[1])(np.full((g["nx"], g["ny"]), np.nan))
        f = {k: grid(st[k]) for k in ("l_std", "ab_std", "l_mean", "a_mean", "b_mean")}
        f["far-near"] = grid(st["l_far"] - st["l_near"])
        f["|far-near|"] = np.abs(f["far-near"])
        n = grid(st["n"])
        gt = gt_grid(seq, g)
        seen = n >= 8
        row = {"gt_cells": int((gt & seen).sum()), "other_cells": int((~gt & seen).sum())}
        for k in names:
            row[k] = auc(f[k][gt & seen], f[k][~gt & seen])
            pool[k][0].append(f[k][gt & seen])
            pool[k][1].append(f[k][~gt & seen])
        if len(it) > 3:
            p = read_costmap(it[3])
            w = (p["water"] >= 1) & seen
            row["pred_true_cells"], row["pred_false_cells"] = int((w & gt).sum()), int((w & ~gt).sum())
            for k in names:
                row["pred " + k] = auc(f[k][w & gt], f[k][w & ~gt])
                pred_pool[k][0].append(f[k][w & gt])
                pred_pool[k][1].append(f[k][w & ~gt])
            lab, m = ndimage.label(ndimage.binary_dilation(w, iterations=2))
            for r in range(1, m + 1):
                c = (lab == r) & w
                if c.sum():
                    reg.append({"seq": seq, "cells": int(c.sum()), "true": bool((c & gt).any()),
                                **{k: float(np.nanmedian(f[k][c])) for k in names}})
        res[seq] = row
        print(seq, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    print("pooled GT water vs other:", {k: round(auc(np.concatenate(pool[k][0]), np.concatenate(pool[k][1])), 3) for k in names})
    if any(pred_pool[k][0] for k in names):
        print("pooled, B2 water cells, true vs false:", {k: auc(np.concatenate(pred_pool[k][0]), np.concatenate(pred_pool[k][1])) for k in names})
    print("regions:")
    for r in sorted(reg, key=lambda x: (x["true"], x["cells"])):
        print(" ", r["seq"], "TRUE " if r["true"] else "false", f"{r['cells']:5d}", {k: round(r[k], 3) for k in names[:4]})
    json.dump({"per_seq": res, "regions": reg}, open(out, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        stats(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
    else:
        a = sys.argv[3:]
        items, i = [], 0
        for x in " ".join(a).split(" , "):
            items.append(x.split())
        evaluate(sys.argv[2], items)

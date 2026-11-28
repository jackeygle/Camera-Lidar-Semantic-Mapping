"""Water analysis: do raw lidar heights separate water from ground, and does a flatness rule extend camera water?

stats <seq> <costmap.bin> <out.npz>   per grid cell, from raw scans (every 2nd scan, 2-15 m, within 0.3 m of the grid's
                                      ground): returns, mean height, height std
eval <out.json> <seq costmap stats>...  variants against GT water cells over known cells: cell precision / recall / IoU,
                                      and per puddle: GT puddles (connected GT cells, gaps up to 0.4 m, >= 10 cells) with
                                      any predicted cell, and predicted regions touching no GT water.
Variants: camera; camera + dark growth (traversability.h); flat growth: cells within reach of a camera water region, with
>= 5 returns, height within dz of the region's median height and height std <= sd; flat or dark growth.
"""
import json
import sys

import numpy as np
from scipy import ndimage

import rellis as R
from eval_costmap import read_costmap
from evaluate_semantic import CLASS_IDS, gt_voxels


def stats(seq, cost_path, out):
    g = read_costmap(cost_path)
    nx, ny, res = g["nx"], g["ny"], g["res"]
    org = np.array([g["kx0"], g["ky0"]])
    gz = g["ground_z"]
    n, s1, s2 = np.zeros((nx, ny)), np.zeros((nx, ny)), np.zeros((nx, ny))
    poses = R.read_poses(seq)
    for i in range(0, len(poses), 2):
        P = poses[i]
        pts = R.read_scan(seq, i)[:, :3].astype(np.float64)
        r = np.linalg.norm(pts, axis=1)
        w = pts[(r >= 2) & (r <= 15)] @ P[:3, :3].T + P[:3, 3]
        ij = np.floor(w[:, :2] / res).astype(np.int64) - org
        ok = np.all((ij >= 0) & (ij < (nx, ny)), axis=1)
        ij, z = ij[ok], w[ok, 2]
        near = np.abs(z - gz[ij[:, 0], ij[:, 1]]) <= 0.3  # NaN ground compares False
        ij, z = ij[near], z[near]
        np.add.at(n, (ij[:, 0], ij[:, 1]), 1)
        np.add.at(s1, (ij[:, 0], ij[:, 1]), z)
        np.add.at(s2, (ij[:, 0], ij[:, 1]), z * z)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        std = np.sqrt(np.maximum(s2 / n - mean * mean, 0))
    np.savez_compressed(out, n=n.astype(np.int32), mean=mean.astype(np.float32), std=std.astype(np.float32))
    print(seq, "cells with returns", int((n > 0).sum()))


def gt_grid(seq, g):
    gk, gc = gt_voxels(seq, g["res"])
    ids = [list(CLASS_IDS).index(6), list(CLASS_IDS).index(31)]
    wk = gk[np.isin(gc, ids)]
    ij = np.stack([(wk >> 38) & 0x7FFFF, (wk >> 19) & 0x7FFFF], 1) - (1 << 18) - [g["kx0"], g["ky0"]]
    ok = np.all((ij >= 0) & (ij < (g["nx"], g["ny"])), axis=1)
    m = np.zeros((g["nx"], g["ny"]), bool)
    m[ij[ok, 0], ij[ok, 1]] = True
    return m


def flat_growth(seed, st, reach, dz, sd):
    """Cells added to each connected seed region; the added set stays connected to the region."""
    lab, k = ndimage.label(ndimage.binary_dilation(seed, iterations=2))  # close small holes between seed cells
    grown = np.zeros_like(seed)
    good = (st["n"] >= 5) & (st["std"] <= sd)
    for idx, sl in enumerate(ndimage.find_objects(lab), start=1):
        pad = reach + 2
        win = tuple(slice(max(0, s.start - pad), s.stop + pad) for s in sl)
        region = (lab[win] == idx) & seed[win]
        z = st["mean"][win][region & good[win]]
        if len(z) < 3:
            continue
        cand = good[win] & (np.abs(st["mean"][win] - np.median(z)) <= dz)
        allowed = ndimage.binary_dilation(region, iterations=reach) & (cand | region)
        l2, _ = ndimage.label(allowed, structure=np.ones((3, 3)))
        keep = np.unique(l2[region])
        grown[win] |= np.isin(l2, keep[keep > 0]) & ~region
    return grown


def score(pred, gt, known):
    p, t = pred & known, gt & known
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
    gl, gn = ndimage.label(ndimage.binary_dilation(t, iterations=2))
    sizes = ndimage.sum(t, gl, np.arange(1, gn + 1)) if gn else np.array([])
    big = np.flatnonzero(sizes >= 10) + 1
    found = np.isin(big, np.unique(gl[p])) if len(big) else np.array([], bool)
    pl, pn = ndimage.label(ndimage.binary_dilation(p, iterations=2))
    hit = np.unique(pl[t])
    return {"tp": tp, "fp": fp, "fn": fn, "puddles": len(big), "found": int(found.sum()), "pred_regions": pn,
            "false_regions": int(pn - np.sum(hit > 0))}


def evaluate(out, items):
    res = {}
    for seq, cost, st_path in items:
        g = read_costmap(cost)
        st = np.load(st_path)
        known = g["cost"] != -1
        gt = gt_grid(seq, g)
        cam, grown = g["water"] == 1, g["water"] >= 1
        v = {"camera": cam, "camera+dark": grown}
        for reach, dz, sd in [(10, .03, .03), (10, .05, .05), (15, .03, .03), (15, .05, .05), (25, .05, .05), (25, .03, .03), (15, .03, .05), (15, .08, .05)]:
            f = flat_growth(cam, st, reach, dz, sd)
            v[f"camera+flat r{reach * .2:.0f}m dz{dz} sd{sd}"] = cam | f
            v[f"camera+dark+flat r{reach * .2:.0f}m dz{dz} sd{sd}"] = grown | f
        m = st["n"] >= 5
        z = {"water std": st["std"][gt & m], "other std": st["std"][~gt & known & m]}
        print(seq, "GT cells", int((gt & known).sum()), "with 5+ returns", int((gt & m).sum()),
              {k: np.round(np.percentile(a, [25, 50, 75]), 3).tolist() for k, a in z.items()})
        res[seq] = {k: score(p, gt, known) for k, p in v.items()}
    names = list(next(iter(res.values())))
    tot = {}
    for k in names:
        a = {f: sum(res[s][k][f] for s in res) for f in next(iter(res.values()))[k]}
        a["iou"] = a["tp"] / max(a["tp"] + a["fp"] + a["fn"], 1)
        a["precision"] = a["tp"] / max(a["tp"] + a["fp"], 1)
        a["recall"] = a["tp"] / max(a["tp"] + a["fn"], 1)
        a["per_seq_iou"] = {s: round(res[s][k]["tp"] / max(res[s][k]["tp"] + res[s][k]["fp"] + res[s][k]["fn"], 1), 3) for s in res}
        tot[k] = a
        print(f"{k:38s} IoU {a['iou']:.3f} P {a['precision']:.3f} R {a['recall']:.3f} | puddles {a['found']}/{a['puddles']} "
              f"false regions {a['false_regions']}/{a['pred_regions']} | {list(a['per_seq_iou'].values())}")
    json.dump({"pooled": tot, "per_seq": res}, open(out, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        stats(*sys.argv[2:5])
    else:
        a = sys.argv[3:]
        evaluate(sys.argv[2], [a[i:i + 3] for i in range(0, len(a), 3)])

"""Obstacle recall of a cost grid against the RELLIS 3D labels.

An obstacle cell is a column holding a GT voxel of a static obstacle class (tree, pole, object, building, log, fence,
barrier, rubble) at 0.3-1.5 m above the grid's mapped ground: the height band a Warthog-sized vehicle would hit.
Persons and vehicles are left out (the GT accumulates every frame, so moving people leave trails in it). Bush is
reported apart, since the cost map only blocks it above 1 m. Low obstacles (0.1-0.3 m, the same classes) are counted
separately: the cost map does not block them by design (ground clearance 0.3 m).
Recall = obstacle cells marked lethal / obstacle cells with known cost, overall, per class, and by distance to the
nearest trajectory pose (near the path the map is denser). Ditches and holes are not labelled in RELLIS: not measured.
--gt-ground: heights above the GT ground instead (median z of GT ground-class voxels within 1 m of the column); the
mapped ground lies about 0.2 m below it on RELLIS, which lets low obstacles into the band.
Run:  python3 scripts/eval_obstacles.py [--gt-ground] <out.json> <seq> <costmap.bin> [<seq> <costmap.bin> ...]
"""
import json
import sys

import numpy as np
from scipy import ndimage

import rellis as R
from eval_costmap import read_costmap
from evaluate_semantic import CLASS_IDS, gt_voxels

HARD = {4: "tree", 5: "pole", 9: "object", 12: "building", 15: "log", 18: "fence", 27: "barrier", 34: "rubble"}
BUSH = 19
BANDS = [("0-5 m", 0, 5), ("5-10 m", 5, 10), ("10-20 m", 10, 20), ("20 m+", 20, 1e9)]


GT_GROUND = False


def gt_ground_grid(seq, g):
    """Median-like GT ground height per column: mean z of GT ground-class voxels within 1 m."""
    gk, gc = gt_voxels(seq, g["res"])
    ids = CLASS_IDS[gc]
    sel = np.isin(ids, [1, 3, 10, 23, 31, 33, 6])
    k = gk[sel]
    v = np.stack([(k >> 38) & 0x7FFFF, (k >> 19) & 0x7FFFF, k & 0x7FFFF], 1).astype(np.int64) - (1 << 18)
    ij = v[:, :2] - [g["kx0"], g["ky0"]]
    ok = np.all((ij >= 0) & (ij < (g["nx"], g["ny"])), axis=1)
    s, n = np.zeros((g["nx"], g["ny"])), np.zeros((g["nx"], g["ny"]))
    np.add.at(s, (ij[ok, 0], ij[ok, 1]), (v[ok, 2] + 0.5) * g["res"])
    np.add.at(n, (ij[ok, 0], ij[ok, 1]), 1)
    w = np.ones((11, 11))
    with np.errstate(invalid="ignore", divide="ignore"):
        return ndimage.convolve(s, w, mode="constant") / ndimage.convolve(n, w, mode="constant")


def columns(seq, g, classes, h0, h1):
    """Grid mask of columns with a GT voxel of the given RELLIS ids at h0..h1 m above the mapped ground, and the class
    of the lowest such voxel per column."""
    gk, gc = gt_voxels(seq, g["res"])
    ids = CLASS_IDS[gc]
    keep = np.isin(ids, list(classes))
    k, ids = gk[keep], ids[keep]
    v = np.stack([(k >> 38) & 0x7FFFF, (k >> 19) & 0x7FFFF, k & 0x7FFFF], 1).astype(np.int64) - (1 << 18)
    ij = v[:, :2] - [g["kx0"], g["ky0"]]
    ok = np.all((ij >= 0) & (ij < (g["nx"], g["ny"])), axis=1)
    ij, z, ids = ij[ok], (v[ok, 2] + 0.5) * g["res"], ids[ok]
    ground = g["gt_ground"] if GT_GROUND else g["ground_z"]
    gz = ground[ij[:, 0], ij[:, 1]]
    h = z - gz
    sel = np.isfinite(gz) & (h > h0) & (h <= h1)
    mask = np.zeros((g["nx"], g["ny"]), bool)
    cls = np.zeros((g["nx"], g["ny"]), np.int16)
    mask[ij[sel, 0], ij[sel, 1]] = True
    cls[ij[sel, 0], ij[sel, 1]] = ids[sel]
    return mask, cls


def main():
    global GT_GROUND
    args = sys.argv[1:]
    if args[0] == "--gt-ground":
        GT_GROUND, args = True, args[1:]
    out, a = args[0], args[1:]
    res = {}
    for seq, path in zip(a[::2], a[1::2]):
        g = read_costmap(path)
        if GT_GROUND:
            g["gt_ground"] = gt_ground_grid(seq, g)
        known, lethal = g["cost"] != -1, g["cost"] == 2
        t = R.read_poses(seq)[:, :3, 3]
        tij = np.floor(t[:, :2] / g["res"]).astype(np.int64) - [g["kx0"], g["ky0"]]
        tij = tij[np.all((tij >= 0) & (tij < (g["nx"], g["ny"])), axis=1)]
        track = np.ones((g["nx"], g["ny"]), bool)
        track[tij[:, 0], tij[:, 1]] = False
        dist = ndimage.distance_transform_edt(track) * g["res"]
        r = {"costmap": path}
        for name, classes, h0, h1 in [("hard 0.3-1.5 m", HARD, 0.3, 1.5), ("bush 0.3-1.5 m", {BUSH: "bush"}, 0.3, 1.5),
                                      ("hard low 0.1-0.3 m", HARD, 0.1, 0.3)]:
            m, cls = columns(seq, g, classes, h0, h1)
            if name.startswith("hard low"):
                m &= ~columns(seq, g, HARD, 0.3, 1.5)[0]  # only columns whose obstacle is all low
            m &= known
            row = {"cells": int(m.sum()), "recall": float(lethal[m].mean()) if m.any() else None}
            row["by_distance"] = {b: (float(lethal[m & (dist >= lo) & (dist < hi)].mean()) if (m & (dist >= lo) & (dist < hi)).any() else None,
                                      int((m & (dist >= lo) & (dist < hi)).sum())) for b, lo, hi in BANDS}
            if len(classes) > 1:
                row["by_class"] = {HARD[c]: (float(lethal[m & (cls == c)].mean()), int((m & (cls == c)).sum()))
                                   for c in classes if (m & (cls == c)).sum() >= 20}
            r[name] = row
            print(f"{seq} {path.split('/')[-1]:34s} {name:20s} cells {row['cells']:6d} recall "
                  f"{row['recall'] if row['recall'] is None else round(row['recall'], 3)} | by distance "
                  + " ".join(f"{b}: {v[0]:.2f} ({v[1]})" if v[0] is not None else f"{b}: - (0)" for b, v in row["by_distance"].items()))
            if "by_class" in row:
                print("      by class:", {k: f"{v[0]:.2f} ({v[1]})" for k, v in sorted(row["by_class"].items(), key=lambda x: -x[1][1])})
        res[f"{seq} {path.split('/')[-1]}"] = r
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Score a build_costmap grid (traversability.h) of a whole sequence.

Water: GT water cells = columns containing a GT voxel labelled puddle or water; scored over columns with known ground,
for camera water (water == 1) and camera + lidar growth (water >= 1): precision, recall, IoU.
Driven footprint: cells within 0.7 m of the trajectory with known cost; share marked lethal (the vehicle drove there,
so lethal is a false obstacle; scripts/traversability.py uses the same footprint).

Run:  python3 -I scripts/eval_costmap.py <seq> <costmap.bin> <out.json>
      python3 -I scripts/eval_costmap.py <seq> --extent      (prints "cx cy cz half zmin zmax" for build_costmap)
"""
import json
import sys

import numpy as np
from scipy import ndimage

import rellis as R
from evaluate_semantic import CLASS_IDS, gt_voxels

RES = 0.2


def extent(seq, margin=30.0):
    t = R.read_poses(seq)[:, :3, 3]
    lo, hi = t.min(0) - margin, t.max(0) + margin
    c = (lo + hi) / 2
    half = float(max(hi[:2] - lo[:2]) / 2)
    return c, half, float(t[:, 2].min() - 15), float(t[:, 2].max() + 20)


def read_costmap(path):
    with open(path, "rb") as f:
        nx, ny, kx0, ky0 = np.frombuffer(f.read(16), np.int32)
        res = np.frombuffer(f.read(8), np.float64)[0]
        a = np.frombuffer(f.read(), np.float32).reshape(-1, ny, nx)
    names = ["cost", "ground_z", "obstacle_h", "clearance", "water"]
    return {"nx": int(nx), "ny": int(ny), "kx0": int(kx0), "ky0": int(ky0), "res": float(res),
            **{n: a[i].T for i, n in enumerate(names[: len(a)])}}  # arrays indexed [i, j]


def main():
    seq = sys.argv[1]
    if sys.argv[2] == "--extent":
        c, half, zmin, zmax = extent(seq)
        print(f"{c[0]:.2f} {c[1]:.2f} {c[2]:.2f} {half:.1f} {zmin:.1f} {zmax:.1f}")
        return
    g = read_costmap(sys.argv[2])
    nx, ny = g["nx"], g["ny"]
    known = g["cost"] != -1.0

    gk, gc = gt_voxels(seq, RES)
    water_ids = [list(CLASS_IDS).index(6), list(CLASS_IDS).index(31)]
    wk = gk[np.isin(gc, water_ids)]
    wij = np.stack([(wk >> 38) & 0x7FFFF, (wk >> 19) & 0x7FFFF], 1) - (1 << 18) - [g["kx0"], g["ky0"]]
    ok = np.all((wij >= 0) & (wij < (nx, ny)), axis=1)
    gt_water = np.zeros((nx, ny), bool)
    gt_water[wij[ok, 0], wij[ok, 1]] = True

    def pr(pred):
        p, t = pred[known], gt_water[known]
        tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
        return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                "iou": tp / max(tp + fp + fn, 1)}

    out = {"seq": seq, "costmap": sys.argv[2], "gt_water_cells_known": int((gt_water & known).sum())}
    if "water" in g:
        out["water_camera"] = pr(g["water"] == 1)
        out["water_camera_lidar"] = pr(g["water"] >= 1)

    # driven footprint
    t = R.read_poses(seq)[:, :3, 3]
    tij = np.floor(t[:, :2] / g["res"]).astype(np.int64) - [g["kx0"], g["ky0"]]
    tij = tij[np.all((tij >= 0) & (tij < (nx, ny)), axis=1)]
    track = np.zeros((nx, ny), bool)
    track[tij[:, 0], tij[:, 1]] = True
    r = int(round(0.7 / g["res"]))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    foot = ndimage.binary_dilation(track, structure=xx ** 2 + yy ** 2 <= r * r) & known
    out["footprint_cells"] = int(foot.sum())
    out["footprint_lethal"] = float((g["cost"][foot] == 2.0).mean())
    if "water" in g:
        out["footprint_water_grown"] = float((g["water"][foot] == 2).mean())
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    msg = f"{seq}: footprint lethal {out['footprint_lethal']:.3f} ({out['footprint_cells']} cells)"
    for k in ("water_camera", "water_camera_lidar"):
        if k in out:
            v = out[k]
            msg += f" | {k} P {v['precision']:.3f} R {v['recall']:.3f} IoU {v['iou']:.3f}"
    print(msg)


if __name__ == "__main__":
    main()

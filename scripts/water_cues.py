"""Fusion item 1: water from lidar + camera cues, evaluated against the RELLIS 3D labels (puddle / water).

Lidar cue 1 (low intensity): wet ground and water reflect weakly. Intensity falls with range, so only ground
returns (within --band of the ground) at --rmin..--rmax m are used; those below --dark count as dark; cell score =
dark returns / those returns (>= --min-rays).
Lidar cue 2 ("missing returns", reported for reference; not informative on RELLIS puddles, which do return):
water often gives no lidar return. For every downward beam (more than 2 deg below the
sensor horizon) that returned nothing, march along the ray and find where it meets the mapped ground (geometry npz of
analyse_geometry.py); that ground cell gets a no-return count. Ground returns (within --band of the ground) give
return counts. Beams that almost never return (vehicle self-occlusion) are excluded. Cell score =
no-returns / (no-returns + returns), defined where there are at least --min-rays of either.
Camera cue: the cell's ground class in the semantic map is puddle or water.
GT: cells containing GT voxels labelled puddle or water.

Run:  python3 -I scripts/water_cues.py <seq> <geometry prefix (no .npz)> <out.json> [--stride 2]
"""
import argparse
import json

import numpy as np

import rellis as R
from evaluate_semantic import CLASS_IDS, gt_voxels

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("geometry")
ap.add_argument("out")
ap.add_argument("--stride", type=int, default=2)
ap.add_argument("--max-range", type=float, default=25.0)
ap.add_argument("--band", type=float, default=0.3)
ap.add_argument("--min-rays", type=int, default=3)
ap.add_argument("--dark", type=float, default=0.002)
ap.add_argument("--rmin", type=float, default=4.0)
ap.add_argument("--rmax", type=float, default=12.0)
a = ap.parse_args()

g = np.load(a.geometry + ".npz")
res, lo = float(g["res"]), g["lo"]
ground = g["ground_z"]
nx, ny = ground.shape
dirs = np.fromfile(R.DATA + "/ouster_beam_dirs.bin", dtype=np.float32).reshape(-1, 3).astype(np.float64)
down = dirs[:, 2] < np.sin(np.radians(-2))
poses = R.read_poses(a.seq)

# beams that (almost) never return: blocked by the vehicle itself
frames = np.arange(0, len(poses), max(1, len(poses) // 150))
noret_freq = np.mean([np.linalg.norm(R.read_scan(a.seq, i)[:, :3], axis=1) < 0.5 for i in frames], axis=0)
usable = down & (noret_freq < 0.5)

ret = np.zeros((nx, ny), np.int64)
dark = np.zeros((nx, ny), np.int64)
win = np.zeros((nx, ny), np.int64)
noret = np.zeros((nx, ny), np.int64)
t = np.arange(2.0, a.max_range, res / 2)
for i in range(0, len(poses), a.stride):
    P = poses[i]
    scan = R.read_scan(a.seq, i)
    pts = scan[:, :3].astype(np.float64)
    r = np.linalg.norm(pts, axis=1)
    # returns near the ground
    sel = (r >= 2.0) & (r <= a.max_range)
    w = pts[sel] @ P[:3, :3].T + P[:3, 3]
    inten, rs = scan[sel, 3], r[sel]
    ij = np.floor(w[:, :2] / res).astype(np.int64) - lo[:2]
    ok = np.all((ij >= 0) & (ij < (nx, ny)), axis=1)
    ij, w, inten, rs = ij[ok], w[ok], inten[ok], rs[ok]
    gz = ground[ij[:, 0], ij[:, 1]]
    near = np.isfinite(gz) & (np.abs(w[:, 2] - gz) <= a.band)
    np.add.at(ret, (ij[near, 0], ij[near, 1]), 1)
    inw = near & (rs >= a.rmin) & (rs <= a.rmax)
    np.add.at(win, (ij[inw, 0], ij[inw, 1]), 1)
    d = inw & (inten < a.dark)
    np.add.at(dark, (ij[d, 0], ij[d, 1]), 1)
    # missing returns: first sample of the ray below the ground
    idx = np.flatnonzero(usable & (r < 0.5))
    if len(idx) == 0:
        continue
    d = dirs[idx] @ P[:3, :3].T
    samples = P[:3, 3][None, None, :] + t[None, :, None] * d[:, None, :]  # (rays, steps, 3)
    sij = np.floor(samples[..., :2] / res).astype(np.int64) - lo[:2]
    inside = np.all((sij >= 0) & (sij < (nx, ny)), axis=2)
    sgz = np.full(inside.shape, np.nan)
    sgz[inside] = ground[sij[inside][:, 0], sij[inside][:, 1]]
    below = np.isfinite(sgz) & (samples[..., 2] <= sgz + 0.05)
    hit = below.any(1)
    first = np.argmax(below, axis=1)
    hij = sij[np.arange(len(idx)), first][hit]
    np.add.at(noret, (hij[:, 0], hij[:, 1]), 1)

total = ret + noret
nr_defined = total >= a.min_rays
nr_score = np.where(nr_defined, noret / np.maximum(total, 1), np.nan)
defined = win >= a.min_rays
score = np.where(defined, dark / np.maximum(win, 1), np.nan)

# GT water cells and camera cue
gk, gc = gt_voxels(a.seq, res)
water_ids = [list(CLASS_IDS).index(6), list(CLASS_IDS).index(31)]
wk = gk[np.isin(gc, water_ids)]
wij = np.stack([(wk >> 38) & 0x7FFFF, (wk >> 19) & 0x7FFFF], 1) - (1 << 18) - lo[:2]
ok = np.all((wij >= 0) & (wij < (nx, ny)), axis=1)
gt_water = np.zeros((nx, ny), bool)
gt_water[wij[ok, 0], wij[ok, 1]] = True
cam_water = np.isin(g["ground_cls"], water_ids) | np.isin(g["obstacle_cls"], water_ids)
mapped = np.isfinite(ground)


def pr(pred, mask):
    p, gtw = pred[mask], gt_water[mask]
    tp, fp, fn = (p & gtw).sum(), (p & ~gtw).sum(), (~p & gtw).sum()
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(tp + fn, 1)), "iou": float(tp / max(tp + fp + fn, 1))}


out = {"seq": a.seq, "geometry": a.geometry, "gt_water_cells": int(gt_water.sum()),
       "gt_water_cells_with_lidar_cue": int((gt_water & defined).sum()),
       "dark_share_water": float(np.nanmean(score[gt_water & defined])) if (gt_water & defined).any() else None,
       "dark_share_other": float(np.nanmean(score[~gt_water & defined])),
       "noreturn_share_water": float(np.nanmean(nr_score[gt_water & nr_defined])) if (gt_water & nr_defined).any() else None,
       "noreturn_share_other": float(np.nanmean(nr_score[~gt_water & nr_defined])),
       "camera": pr(cam_water, mapped)}
for th in [0.3, 0.5, 0.7]:
    lid = defined & (score >= th)
    out[f"lidar@{th}"] = pr(lid, mapped)
    out[f"camera_or_lidar@{th}"] = pr(cam_water | lid, mapped)
    out[f"camera_and_lidar@{th}"] = pr(cam_water & lid, mapped)
# camera cell confirmed by any missing return within 1 m (puddle edges are fuzzy)
from scipy import ndimage

for th in [0.3, 0.5]:
    lid_near = ndimage.binary_dilation(defined & (score >= th), iterations=5)
    out[f"camera_and_lidar_near@{th}"] = pr(cam_water & lid_near, mapped)
    # lidar extends camera puddles: dark cells within 1 m of a camera water cell are added
    grow = ndimage.binary_dilation(cam_water, iterations=5) & defined & (score >= th) & mapped
    out[f"camera_grow@{th}"] = pr(cam_water | grow, mapped)
    out[f"camera_near_and_grow@{th}"] = pr((cam_water & lid_near) | grow, mapped)
json.dump(out, open(a.out, "w"), indent=1)
print(f"{a.seq}: GT water cells {out['gt_water_cells']} (with lidar cue {out['gt_water_cells_with_lidar_cue']}); "
      f"dark share water {out['dark_share_water']:.3f} other {out['dark_share_other']:.3f}; no-return share water "
      f"{out['noreturn_share_water']:.3f} other {out['noreturn_share_other']:.3f}")
for k, v in out.items():
    if isinstance(v, dict):
        print(f"  {k:28s} precision {v['precision']:.3f} recall {v['recall']:.3f} IoU {v['iou']:.3f} (tp {v['tp']}, fp {v['fp']})")

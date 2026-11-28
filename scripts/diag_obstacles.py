"""Why are non-tree obstacles (log, barrier, rubble, object, fence, pole, building) missed by the cost grid?

For every obstacle cell of eval_obstacles.py (GT voxel of the class at 0.3-1.5 m above the mapped ground) per class:
  - lethal share, and among the missed: share where the map sees nothing above its ground band (obstacle_h = 0)
  - ground raise: map ground minus the GT ground (median z of GT ground-class voxels within 1 m), median and share > 0.2 m
  - GT obstacle top above the GT ground (how tall the obstacle really is)
  - class of the map's labelled occupied voxels in the column above the map ground (majority over the missed cells)
Run:  python3 scripts/diag_obstacles.py <seq> <costmap.bin> <run prefix (for _semantic.bin)>
"""
import collections
import sys

import numpy as np
from scipy import ndimage

import rellis as R
from eval_costmap import read_costmap
from evaluate_semantic import CLASS_IDS, REC, gt_voxels

seq, cost, prefix = sys.argv[1:4]
g = read_costmap(cost)
res, shape = g["res"], (g["nx"], g["ny"])
org = np.array([g["kx0"], g["ky0"]])
known, lethal = g["cost"] != -1, g["cost"] == 2
gk, gc = gt_voxels(seq, res)
ids = CLASS_IDS[gc]
v = np.stack([(gk >> 38) & 0x7FFFF, (gk >> 19) & 0x7FFFF, gk & 0x7FFFF], 1).astype(np.int64) - (1 << 18)
ij = v[:, :2] - org
ok = np.all((ij >= 0) & (ij < shape), axis=1)
ij, z, ids = ij[ok], (v[ok, 2] + 0.5) * res, ids[ok]

# GT ground per column: median z of GT ground-class voxels within 1 m (5 cells)
ground_ids = [1, 3, 10, 23, 31, 33, 6]
gs = np.zeros(shape); gn = np.zeros(shape)
sel = np.isin(ids, ground_ids)
np.add.at(gs, (ij[sel, 0], ij[sel, 1]), z[sel]); np.add.at(gn, (ij[sel, 0], ij[sel, 1]), 1)
k = np.ones((11, 11))
with np.errstate(invalid="ignore", divide="ignore"):
    gt_ground = ndimage.convolve(gs, k, mode="constant") / ndimage.convolve(gn, k, mode="constant")

# map semantic classes per column above the map ground (0.3-1.5 m), from the exported voxels
rec = np.fromfile(prefix + "_semantic.bin", dtype=REC)
rv = np.floor(rec["xyz"] / res).astype(np.int64)
rij = rv[:, :2] - org
rok = np.all((rij >= 0) & (rij < shape), axis=1) & (rec["p_occ"] >= 0.5)
rij, rz, rcls = rij[rok], rec["xyz"][rok, 2], CLASS_IDS[rec["count"][rok].argmax(1)]
rh = rz - g["ground_z"][rij[:, 0], rij[:, 1]]
inband = (rh > 0.3) & (rh <= 1.5)
col_cls = collections.defaultdict(collections.Counter)
for a, b, c in zip(rij[inband, 0], rij[inband, 1], rcls[inband]):
    col_cls[(a, b)][c] += 1

gz = g["ground_z"][ij[:, 0], ij[:, 1]]
h = z - gz
print(f"{seq} {cost.split('/')[-1]}")
for cid in [15, 27, 34, 9, 18, 5, 12, 4]:
    s = (ids == cid) & np.isfinite(gz) & (h > 0.3) & (h <= 1.5)
    if s.sum() == 0:
        continue
    m = np.zeros(shape, bool); m[ij[s, 0], ij[s, 1]] = True; m &= known
    if m.sum() < 20:
        continue
    miss = m & ~lethal
    raise_ = (g["ground_z"] - gt_ground)[miss]
    raise_ = raise_[np.isfinite(raise_)]
    # true obstacle height: top of GT voxels of this class above GT ground, per column
    top = np.full(shape, -np.inf)
    a = (ids == cid)
    np.maximum.at(top, (ij[a, 0], ij[a, 1]), z[a])
    th = (top - gt_ground)[m]
    th = th[np.isfinite(th)]
    mc = collections.Counter()
    for a, b in zip(*np.nonzero(miss)):
        if (a, b) in col_cls:
            mc[col_cls[(a, b)].most_common(1)[0][0]] += 1
        else:
            mc["(none)"] += 1
    tot = sum(mc.values())
    print(f"  {R.NAMES[cid]:9s} cells {m.sum():6d} lethal {lethal[m].mean():.2f} | missed {miss.sum():5d}: map sees nothing above ground band "
          f"{(g['obstacle_h'][miss] == 0).mean():.0%}, ground raised by >0.2 m {np.mean(raise_ > 0.2) if len(raise_) else float('nan'):.0%} "
          f"(median {np.median(raise_) if len(raise_) else float('nan'):+.2f} m) | true top above GT ground p50 {np.median(th):.2f} m "
          f"| map class in band of missed: " + ", ".join(f"{R.NAMES.get(int(c), c) if c != '(none)' else c} {n / tot:.0%}" for c, n in mc.most_common(4)))

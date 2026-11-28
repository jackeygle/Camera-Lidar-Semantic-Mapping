"""Fusion item 3: are predicted labels consistent with the geometry, and does a geometry rule fix the inconsistent ones?

Height of each labelled voxel above the mapped ground of its column (geometry npz of analyse_geometry.py), binned.
Per predicted navigation group and height bin: voxels, group accuracy against the GT voxel map and the GT group mix.
Rule tested: a voxel predicted as a ground-type class (ground / water group) more than --max-ground-h above the ground
is re-labelled with its most-voted non-ground class when it has one (counts in <prefix>_semantic.bin); else unchanged.

Run:  python3 -I scripts/consistency_check.py <seq> <run prefix> <geometry prefix> <out.json>
"""
import argparse
import json

import numpy as np

import rellis as R
from evaluate_semantic import CLASS_IDS, REC, gt_voxels, pack

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("prefix")
ap.add_argument("geometry")
ap.add_argument("out")
ap.add_argument("--max-ground-h", type=float, nargs="+", default=[0.3, 0.5, 1.0])
a = ap.parse_args()

GROUP = R.GROUP_OF[CLASS_IDS].astype(np.int64) - 1  # compact class -> 0 ground, 1 vegetation, 2 water, 3 obstacle
GNAMES = R.GROUP_NAMES[1:]
BINS = [(-9, -0.3), (-0.3, 0.3), (0.3, 1.0), (1.0, 3.0), (3.0, 99)]

g = np.load(a.geometry + ".npz")
res, lo, ground = float(g["res"]), g["lo"], g["ground_z"]
r = np.fromfile(a.prefix + "_semantic.bin", dtype=REC)
vk = np.floor(r["xyz"] / res).astype(np.int64)
ij = vk[:, :2] - lo[:2]
inside = np.all((ij >= 0) & (ij < ground.shape), axis=1)
gz = np.full(len(r), np.nan)
gz[inside] = ground[ij[inside, 0], ij[inside, 1]]
h = r["xyz"][:, 2] - gz
counts = r["count"].astype(np.int64)
pred = counts.argmax(1)

gk, gc = gt_voxels(a.seq, res)
_, gi, pi = np.intersect1d(gk, pack(vk), assume_unique=True, return_indices=True)
sel = np.isfinite(h[pi])
gi, pi = gi[sel], pi[sel]
tg, pg, hh = GROUP[gc[gi]], GROUP[pred[pi]], h[pi]

out = {"seq": a.seq, "prefix": a.prefix, "voxels": int(len(pi)), "group_acc": float((tg == pg).mean()), "bins": []}
print(f"{a.seq} {a.prefix.split('/')[-1]}: {len(pi)} voxels with GT and ground, group acc {out['group_acc']:.4f}")
for grp in range(4):
    for b0, b1 in BINS:
        m = (pg == grp) & (hh > b0) & (hh <= b1)
        if m.sum() == 0:
            continue
        mix = np.bincount(tg[m], minlength=4) / m.sum()
        out["bins"].append({"pred": GNAMES[grp], "h": [b0, b1], "n": int(m.sum()), "acc": float(mix[grp]),
                            "gt_mix": dict(zip(GNAMES, mix.round(3).tolist()))})
        print(f"  pred {GNAMES[grp]:10s} h ({b0:5.1f},{b1:5.1f}]  n {m.sum():8d}  acc {mix[grp]:.3f}  GT "
              + " ".join(f"{n[:4]} {v:.2f}" for n, v in zip(GNAMES, mix)))

ground_type = np.isin(GROUP, [0, 2])
for t in a.max_ground_h:
    alt = counts.copy()
    alt[:, ground_type] = 0
    fix = ground_type[pred] & (h > t) & (alt.max(1) > 0)
    new = np.where(fix, alt.argmax(1), pred)
    ng = GROUP[new[pi]]
    changed = fix[pi]
    res_t = {"max_ground_h": t, "changed": int(changed.sum()), "acc_changed_before": float((tg == pg)[changed].mean()),
             "acc_changed_after": float((tg == ng)[changed].mean()), "group_acc_after": float((tg == ng).mean())}
    out[f"rule@{t}"] = res_t
    print(f"  rule h > {t}: {res_t['changed']} voxels changed, their acc {res_t['acc_changed_before']:.3f} -> "
          f"{res_t['acc_changed_after']:.3f}; overall {out['group_acc']:.4f} -> {res_t['group_acc_after']:.4f}")
json.dump(out, open(a.out, "w"), indent=1)

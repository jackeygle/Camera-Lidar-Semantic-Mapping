"""Step 6: compare a semantic voxel map (build_semantic_map *_semantic.bin) with a ground-truth voxel map built from
the RELLIS-3D per-point 3D labels.

GT voxel label = majority of the GT labels of all points (every frame, same range filter as the mapper) falling in
the voxel. Predicted label = arg-max of the voxel's class counts. Scores are computed on voxels that have both, for
the 18 fine classes and for the 4 navigation groups (rellis.GROUPS).

Run:  python3 -I scripts/evaluate_semantic.py <seq> <pred_prefix> [<pred_prefix> ...] [--res 0.2] [--json out.json]
"""
import argparse
import json
import os

import numpy as np

import rellis as R

CLASS_IDS = np.array([1, 3, 4, 5, 6, 8, 9, 10, 12, 15, 17, 18, 19, 23, 27, 31, 33, 34])  # = semantic_layer.h
NC = len(CLASS_IDS)
COMPACT = np.full(256, -1, np.int64)
COMPACT[CLASS_IDS] = np.arange(NC)
CACHE = "/scratch/work/zhangx29/rellis_semantic_mapping/outputs/gt_cache"
REC = np.dtype([("xyz", "<f4", 3), ("p_occ", "<f4"), ("count", "u1", NC), ("reserved", "u1", 24 - NC)])
DEC = np.dtype([("frame", "<u4"), ("point", "<u4"), ("rellis_id", "u1"), ("occluded", "u1"), ("pad", "u1", 2)])


def pack(keys):
    """int64 voxel key, 3 x 19 bits (+-52 km at 0.2 m). Small enough that pack * NC + class still fits in int64."""
    k = keys.astype(np.int64) + (1 << 18)
    assert k.min() >= 0 and k.max() < (1 << 19), "map extent exceeds the packed key range"
    return (k[:, 0] << 38) | (k[:, 1] << 19) | k[:, 2]


def gt_voxels(seq, res, min_range=2.0, max_range=30.0):
    """(packed keys, majority compact class) of GT voxels; cached."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"gt_{seq}_res{res}_r{min_range}-{max_range}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["key"], d["cls"]
    poses = R.read_poses(seq)
    U = np.zeros(0, np.int64)  # unique (voxel * NC + class) codes
    C = np.zeros(0, np.int64)  # point counts per code
    batch = []
    for i in range(len(poses)):
        pts = R.read_scan(seq, i)[:, :3].astype(np.float64)
        lab = COMPACT[R.read_point_labels(seq, i)]
        r = np.linalg.norm(pts, axis=1)
        m = (r >= min_range) & (r <= max_range) & (lab >= 0)
        w = pts[m] @ poses[i][:3, :3].T + poses[i][:3, 3]
        batch.append(pack(np.floor(w / res)) * NC + lab[m])
        if len(batch) == 100 or i == len(poses) - 1:  # merge batch counts into (U, C)
            u, c = np.unique(np.concatenate(batch), return_counts=True)
            U, inv = np.unique(np.concatenate([U, u]), return_inverse=True)
            C = np.bincount(inv, weights=np.concatenate([C, c])).astype(np.int64)
            batch = []
    # majority vote over classes per voxel
    vox, cls = U // NC, U % NC
    order = np.lexsort((-C, vox))
    vox, cls = vox[order], cls[order]
    first = np.r_[True, vox[1:] != vox[:-1]]
    key, cls = vox[first], cls[first]
    np.savez(path, key=key, cls=cls)
    return key, cls


def load_pred(prefix, res):
    r = np.fromfile(prefix + "_semantic.bin", dtype=REC)
    key = pack(np.floor(r["xyz"] / res))
    return key, r["count"].argmax(1), r["count"].sum(1), r["p_occ"]


def decision_stats(seq, prefix):
    """Point-level check of the visibility test: how often the image label disagrees with the point's own 3D GT label,
    separately for accepted and rejected points (fine classes and navigation groups). None if no decisions file."""
    path = prefix + "_decisions.bin"
    if not os.path.exists(path):
        return None
    d = np.fromfile(path, dtype=DEC)
    if len(d) == 0:  # --target pixels has no per-point decisions
        return None
    gt = np.empty(len(d), np.uint16)
    starts = np.r_[0, np.flatnonzero(np.diff(d["frame"])) + 1, len(d)]
    for a, b in zip(starts[:-1], starts[1:]):
        gt[a:b] = R.read_point_labels(seq, int(d["frame"][a]))[d["point"][a:b]]
    keep = COMPACT[gt] >= 0  # GT void / unmapped
    img, gt, occ = d["rellis_id"][keep], gt[keep], d["occluded"][keep].astype(bool)
    wrong = img != gt
    gwrong = R.GROUP_OF[img] != R.GROUP_OF[gt]
    out = {"points": int(len(img)), "rejected_frac": float(occ.mean())}
    for name, sel in [("accepted", ~occ), ("rejected", occ)]:
        out[name] = {"n": int(sel.sum()),
                     "err": float(wrong[sel].mean()) if sel.any() else None,
                     "group_err": float(gwrong[sel].mean()) if sel.any() else None}
    # share of all wrong labels that the test removed (recall of errors) and of removed points that were wrong
    out["errors_removed"] = float((wrong & occ).sum() / max(wrong.sum(), 1))
    out["group_errors_removed"] = float((gwrong & occ).sum() / max(gwrong.sum(), 1))
    return out


def scores(gt, pred, n):
    cm = np.bincount(gt * n + pred, minlength=n * n).reshape(n, n)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1) - tp
    present = cm.sum(1) > 0
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    return {"acc": float(tp.sum() / cm.sum()), "miou": float(np.nanmean(iou[present])), "iou": iou.tolist(),
            "support": cm.sum(1).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--res", type=float, default=0.2)
    ap.add_argument("--min-obs", type=int, default=1, help="ignore voxels with fewer label observations")
    ap.add_argument("--json")
    a = ap.parse_args()

    gk, gc = gt_voxels(a.seq, a.res)
    group_of = R.GROUP_OF[CLASS_IDS].astype(np.int64) - 1  # compact class -> group 0..3
    results = {}
    print(f"seq {a.seq}: GT voxels {len(gk)}")
    print(f"{'prediction':30s} {'voxels':>8s} {'matched':>8s} {'acc':>6s} {'mIoU':>6s} {'g-acc':>6s} {'g-mIoU':>6s}"
          f" | {'rej%':>5s} {'err-acc':>7s} {'err-rej':>7s} {'gerr-acc':>8s} {'gerr-rej':>8s}")
    for p in a.preds:
        pk, pc, nobs, _ = load_pred(p, a.res)
        keep = nobs >= a.min_obs
        pk, pc = pk[keep], pc[keep]
        common, gi, pi = np.intersect1d(gk, pk, assume_unique=True, return_indices=True)
        g, q = gc[gi], pc[pi]
        fine = scores(g, q, NC)
        grp = scores(group_of[g], group_of[q], 4)
        name = os.path.basename(p)
        dec = decision_stats(a.seq, p)
        results[name] = {"voxels": int(len(pk)), "matched": int(len(common)), "fine": fine, "group": grp,
                         "decisions": dec}
        line = (f"{name:30s} {len(pk):8d} {len(common):8d} {fine['acc']:6.3f} {fine['miou']:6.3f} "
                f"{grp['acc']:6.3f} {grp['miou']:6.3f}")
        if dec:
            f = lambda x: f"{x:.3f}" if x is not None else "  -  "
            line += (f" | {100 * dec['rejected_frac']:5.1f} {f(dec['accepted']['err']):>7s} {f(dec['rejected']['err']):>7s}"
                     f" {f(dec['accepted']['group_err']):>8s} {f(dec['rejected']['group_err']):>8s}")
        print(line)
    if a.json:
        json.dump({"seq": a.seq, "classes": CLASS_IDS.tolist(), "groups": R.GROUP_NAMES[1:], "results": results},
                  open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

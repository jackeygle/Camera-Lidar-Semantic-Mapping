"""Fusion item 2: camera + lidar-label fusion variants on the held-out frames (00001 all, 00000 1706-2846,
00002 2158-4146), pooled, k = 1. Besides all labelled voxels, scores the camera region = voxels the camera-only map of
the same labels labels (does the lidar label spoil what the camera saw?) and the rest (what the lidar label adds).

Writes outputs/full/summary/fusion_item2.md.
Run:  python3 -I scripts/summarise_fusion.py
"""
import os

import numpy as np

import rellis as R
from evaluate_semantic import CLASS_IDS, NC, gt_voxels, load_pred

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping/outputs/full/semantic"
GROUP = R.GROUP_OF[CLASS_IDS].astype(np.int64) - 1
SEGS = [("00001", "ho_", ""), ("00000", "ho1706_", "ho1706_"), ("00002", "ho2158_", "ho2158_")]  # (seq, ho, o)
# (label, camera-only run, fused run), run names with "ho:" / "o:" telling which table prefix they use
VARIANTS = {
    "human": ("ho:human_zb32", [("Camera only", "ho:human_zb32"),
                                ("Joint vote, lidar weight 1 (confidence)", "ho:human_zb32_lidconf"),
                                ("Joint vote, lidar weight 0.25 + weighted votes", "o:o_zb32_lidw0.25_wv"),
                                ("Lidar only outside the camera FOV", "o:o_zb32_lidfov"),
                                ("Separate counts, camera priority", "o:o_zb32_lidsep")]),
    "hrnet": ("ho:hr_zb32", [("Camera only", "ho:hr_zb32"),
                             ("Joint vote, lidar weight 1 (confidence)", "ho:hr_zb32_lidconf"),
                             ("Joint vote, lidar weight 0.25 + weighted votes", "o:o_hr_zb32_lidw0.25_wv"),
                             ("Lidar only outside the camera FOV", "o:o_hr_zb32_lidfov"),
                             ("Separate counts, camera priority", "o:o_hr_zb32_lidsep")]),
}


def path(seq, ho, o, run):
    kind, name = run.split(":")
    return os.path.join(ROOT, seq, (ho if kind == "ho" else o) + name)


def score(cm):
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1) - tp
    iou = np.where(den > 0, tp / np.maximum(den, 1), np.nan)
    return float(tp.sum() / max(cm.sum(), 1)), float(np.nanmean(iou[cm.sum(1) > 0]))


def main():
    lines = ["# Fusion item 2: separate camera / lidar-label counts\n\n",
             "Held-out frames pooled (00001 all, 00000 1706-2846, 00002 2158-4146), k = 1. Camera region = voxels the "
             "camera-only map labels; outside = the voxels only the lidar labels reach.\n\n"]
    gt = {s: gt_voxels(s, 0.2) for s, _, _ in SEGS}
    for labels, (cam_run, rows) in VARIANTS.items():
        cam_keys = {s: load_pred(path(s, ho, o, cam_run), 0.2)[0] for s, ho, o in SEGS}
        lines.append(f"## Camera labels: {labels}\n\n| Fusion | Voxels | Acc 4 groups | mIoU 4 groups | Acc 18 cl. "
                     "| Acc 4 groups, camera region | Acc 4 groups, outside |\n|---|---:|---:|---:|---:|---:|---:|\n")
        for label, run in rows:
            cm_f, cm_g = np.zeros((NC, NC), np.int64), np.zeros((4, 4), np.int64)
            cam_ok = cam_n = out_ok = out_n = 0
            missing = False
            for s, ho, o in SEGS:
                p = path(s, ho, o, run)
                if not os.path.exists(p + "_semantic.bin"):
                    missing = True
                    break
                gk, gc = gt[s]
                pk, pc, _, _ = load_pred(p, 0.2)
                _, gi, pi = np.intersect1d(gk, pk, assume_unique=True, return_indices=True)
                t, q = gc[gi], pc[pi]
                cm_f += np.bincount(t * NC + q, minlength=NC * NC).reshape(NC, NC)
                cm_g += np.bincount(GROUP[t] * 4 + GROUP[q], minlength=16).reshape(4, 4)
                inc = np.isin(pk[pi], cam_keys[s])
                ok = GROUP[t] == GROUP[q]
                cam_ok, cam_n = cam_ok + ok[inc].sum(), cam_n + inc.sum()
                out_ok, out_n = out_ok + ok[~inc].sum(), out_n + (~inc).sum()
            if missing:
                lines.append(f"| {label} | (missing) | | | | | |\n")
                continue
            ga, gm = score(cm_g)
            fa, _ = score(cm_f)
            outside = f"{out_ok / out_n:.3f}" if out_n else "–"
            lines.append(f"| {label} | {int(cm_g.sum()):,} | {ga:.3f} | {gm:.3f} | {fa:.3f} | {cam_ok / cam_n:.3f} | "
                         f"{outside} |\n")
        lines.append("\n")
    out = "/scratch/work/zhangx29/rellis_semantic_mapping/outputs/full/summary/fusion_item2.md"
    open(out, "w").write("".join(lines))
    print("".join(lines))


if __name__ == "__main__":
    main()

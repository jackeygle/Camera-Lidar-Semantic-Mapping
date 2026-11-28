"""Summaries of the optimisation runs.

  optim (jobs/optim_ab.txt): lidar labels (A) and observation weights (B) on top of points + z-buffer 32 px.
      Selection sequence 00001 and the pooled test sequences 00000/00002/00003/00004 (networks trained on frames of
      the test sequences: optimistic for anything using network labels).
  heldout (jobs/heldout.txt): frames neither network was trained on (00001 all, 00000 1706-2846, 00002 2158-4146),
      pooled.

Writes outputs/full/summary/optim_table.md, heldout_table.md and optim.json.
Run:  python3 -I scripts/summarise_optim.py
"""
import json
import os

import numpy as np

import rellis as R
from evaluate_semantic import CLASS_IDS, NC, gt_voxels, load_pred

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping/outputs/full"
GROUP = R.GROUP_OF[CLASS_IDS].astype(np.int64) - 1
OPTIM = [("o_zb32", "Anchor: points + z-buffer 32 px (human camera labels)"),
         ("o_lidonly", "SalsaNext lidar labels only (no camera)"),
         ("o_zb32_lid", "Anchor + lidar labels (all points)"),
         ("o_zb32_lidout", "Anchor + lidar labels outside the image"),
         ("o_zb32_lidw0.5", "Anchor + lidar labels, weight 0.5"),
         ("o_zb32_lidconf", "Anchor + lidar labels weighted by confidence"),
         ("o_zb32_edge5", "Anchor + edge down-weighting (5 px, 0.3)"),
         ("o_zb32_range20", "Anchor + range decay (20 m)"),
         ("o_zb32_wv", "Anchor + weighted votes"),
         ("o_zb32_edge5_wv", "Anchor + edge down-weighting + weighted votes"),
         ("o_zb32_lidconf_edge5_wv", "Anchor + lidar (confidence) + edge + weighted votes")]
HELDOUT = [("human_none", "Human camera labels, no visibility test"),
           ("human_zb32", "Human camera labels + z-buffer 32 px"),
           ("lidonly", "SalsaNext lidar labels only"),
           ("human_zb32_lid", "Human camera + z-buffer + lidar labels"),
           ("human_zb32_lidout", "Human camera + z-buffer + lidar outside the image"),
           ("human_zb32_lidconf", "Human camera + z-buffer + lidar (confidence)"),
           ("hrsub_none", "HRNet on the human-labelled frames, no visibility test"),
           ("hr_none", "HRNet on all frames, no visibility test"),
           ("hr_zb32", "HRNet on all frames + z-buffer 32 px"),
           ("hr_zb32_lidconf", "HRNet + z-buffer + lidar (confidence): no human labels"),
           ("hr_zb32_lidconf_edge5_wv", "HRNet + z-buffer + lidar + edge + weighted votes: no human labels")]
HO_SEGS = [("00001", "ho"), ("00000", "ho1706"), ("00002", "ho2158")]


def pooled(runs, k_min=1):
    """runs: list of (seq, prefix). Pooled 18-class and group confusion matrices."""
    cm_f = np.zeros((NC, NC), np.int64)
    cm_g = np.zeros((4, 4), np.int64)
    n = 0
    for seq, prefix in runs:
        gk, gc = gt_voxels(seq, 0.2)
        pk, pc, nobs, _ = load_pred(prefix, 0.2)
        keep = nobs >= k_min
        _, gi, pi = np.intersect1d(gk, pk[keep], assume_unique=True, return_indices=True)
        p = pc[keep][pi]
        cm_f += np.bincount(gc[gi] * NC + p, minlength=NC * NC).reshape(NC, NC)
        cm_g += np.bincount(GROUP[gc[gi]] * 4 + GROUP[p], minlength=16).reshape(4, 4)
        n += len(gi)

    def m(cm):
        tp = np.diag(cm).astype(float)
        den = cm.sum(0) + cm.sum(1) - tp
        iou = np.where(den > 0, tp / np.maximum(den, 1), np.nan)
        return float(tp.sum() / max(cm.sum(), 1)), float(np.nanmean(iou[cm.sum(1) > 0]))

    (fa, fm), (ga, gm) = m(cm_f), m(cm_g)
    return {"voxels": n, "acc": fa, "miou": fm, "g_acc": ga, "g_miou": gm}


def row(label, r):
    return (f"| {label} | {r['voxels']:,} | {r['acc']:.3f} | {r['miou']:.3f} | {r['g_acc']:.3f} | "
            f"{r['g_miou']:.3f} |\n")


HEAD = ("| Method | Labelled voxels | Acc (18 cl.) | mIoU (18 cl.) | Acc (4 groups) | mIoU (4 groups) |\n"
        "|---|---:|---:|---:|---:|---:|\n")


def main():
    out = {"optim": {}, "heldout": {}}
    tests = ["00000", "00002", "00003", "00004"]
    with open(os.path.join(ROOT, "summary", "optim_table.md"), "w") as f:
        for title, seqs in [("Selection sequence 00001 (unseen by both networks)", ["00001"]),
                            ("Test sequences 00000/00002/00003/00004 pooled (networks saw most of these frames)",
                             tests)]:
            f.write(f"### {title}\n\n" + HEAD)
            for name, label in OPTIM:
                r = pooled([(s, os.path.join(ROOT, "semantic", s, name)) for s in seqs])
                out["optim"].setdefault(name, {})[",".join(seqs)] = r
                f.write(row(label, r))
                print(f"{title[:22]:22s} {name:26s} voxels {r['voxels']:8d} acc {r['acc']:.3f} "
                      f"mIoU {r['miou']:.3f} g-acc {r['g_acc']:.3f}")
            f.write("\n")
    with open(os.path.join(ROOT, "summary", "heldout_table.md"), "w") as f:
        f.write("Frames neither network was trained on (00001 all, 00000 frames 1706-2846, 00002 frames 2158-4146), "
                "pooled; k = 1.\n\n" + HEAD)
        for name, label in HELDOUT:
            r = pooled([(s, os.path.join(ROOT, "semantic", s, f"{tag}_{name}")) for s, tag in HO_SEGS])
            out["heldout"][name] = r
            f.write(row(label, r))
            print(f"heldout {name:26s} voxels {r['voxels']:8d} acc {r['acc']:.3f} mIoU {r['miou']:.3f} "
                  f"g-acc {r['g_acc']:.3f} g-mIoU {r['g_miou']:.3f}")
    json.dump(out, open(os.path.join(ROOT, "summary", "optim.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

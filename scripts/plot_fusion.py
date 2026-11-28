"""Figures for the fusion items (PNG, outputs/full/figures/).

  water <seq> <run>       camera water vs camera + lidar growth on the costmap grid, scored against GT water cells
                          (crop around the largest GT water cluster)
  dynamic <seq> <hold0 run> <hold run>
                          lethal cells around the driven path: moving classes kept, without and with clearing

Run:  python3 -I scripts/plot_fusion.py water 00004 w_cam
      python3 -I scripts/plot_fusion.py dynamic 00001 d_hold0 d6_hold10
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy import ndimage

import rellis as R
from eval_costmap import read_costmap
from evaluate_semantic import CLASS_IDS, gt_voxels

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping/outputs/full"
FIG = os.path.join(ROOT, "figures")


def gt_water_grid(seq, g):
    gk, gc = gt_voxels(seq, g["res"])
    ids = [list(CLASS_IDS).index(6), list(CLASS_IDS).index(31)]
    wk = gk[np.isin(gc, ids)]
    ij = np.stack([(wk >> 38) & 0x7FFFF, (wk >> 19) & 0x7FFFF], 1) - (1 << 18) - [g["kx0"], g["ky0"]]
    ok = np.all((ij >= 0) & (ij < (g["nx"], g["ny"])), axis=1)
    m = np.zeros((g["nx"], g["ny"]), bool)
    m[ij[ok, 0], ij[ok, 1]] = True
    return m


def water(seq, run):
    g = read_costmap(f"{ROOT}/pipeline/{seq}/{run}_costmap_v2.bin")
    known = g["cost"] != -1
    gt = gt_water_grid(seq, g) & known
    lab, n = ndimage.label(ndimage.binary_dilation(gt, iterations=10))
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    ci, cj = np.argwhere(lab == big).mean(0).astype(int)
    h = int(8 / g["res"])
    sl = (slice(max(0, ci - h), ci + h), slice(max(0, cj - h), cj + h))
    # 0 unknown, 1 known ground, 2 TP, 3 FP, 4 FN
    cmap = ListedColormap(["white", "#d9d9d9", "#1f77b4", "#ff7f0e", "#d62728"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), constrained_layout=True)
    for ax, (title, pred) in zip(axes, [("Camera only", g["water"] == 1), ("Camera + lidar growth", g["water"] >= 1)]):
        img = np.where(known, 1, 0)
        img = np.where(pred & gt, 2, np.where(pred & ~gt & known, 3, np.where(~pred & gt, 4, img)))
        tp, fp, fn = (img == 2).sum(), (img == 3).sum(), (img == 4).sum()
        p, t = pred[known], gt[known]
        iou = (p & t).sum() / max((p | t).sum(), 1)
        ax.imshow(img[sl].T, origin="lower", cmap=cmap, vmin=0, vmax=4, interpolation="nearest",
                  extent=[0, img[sl].shape[0] * g["res"], 0, img[sl].shape[1] * g["res"]])
        ax.set_title(f"{title}\nwater IoU, whole sequence: {iou:.3f}\nthis crop: {tp} correct, {fp} wrong, {fn} missed cells",
                     fontsize=10)
        ax.set_xlabel("m")
    axes[0].set_ylabel("m")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ["#1f77b4", "#ff7f0e", "#d62728", "#d9d9d9"]]
    fig.legend(handles, ["water, correct", "water, wrong", "water missed", "known ground"], loc="lower center",
               ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"RELLIS {seq}: puddles in the traversability grid (0.2 m cells)")
    out = f"{FIG}/fusion_water_{seq}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(out)


def dynamic(seq, run0, run1):
    T = R.read_poses(seq)[:, :3, 3]
    panels = [("Moving classes dropped by the costmap\n(no trails, but people in front vanish too)", run0, ""),
              ("Moving classes kept, no clearing\n(people kept, trails block the path)", run0, "_keepdyn"),
              ("Only stale moving voxels dropped (no person vote for 10 scans)\n(people kept, no trails)", run1, "_recent")]
    grids = [read_costmap(f"{ROOT}/pipeline/{seq}/{r}_costmap{v}.bin") for _, r, v in panels]
    g0 = grids[0]
    res = g0["res"]
    tij = np.floor(T[:, :2] / res).astype(int) - [g0["kx0"], g0["ky0"]]
    track = np.zeros((g0["nx"], g0["ny"]), bool)
    track[tij[:, 0], tij[:, 1]] = True
    r = int(round(0.7 / res))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    foot = ndimage.binary_dilation(track, structure=xx ** 2 + yy ** 2 <= r * r)
    # crop: the 60 m stretch of track with the most extra lethal cells in the uncleared map
    extra = foot & (grids[1]["cost"] == 2) & (grids[0]["cost"] != 2)
    pts = np.argwhere(extra)
    ci, cj = np.median(pts, 0).astype(int) if len(pts) else tij[len(tij) // 2]
    h = int(30 / res)
    sl = (slice(max(0, ci - h), ci + h), slice(max(0, cj - h), cj + h))
    cmap = ListedColormap(["white", "#e8e8e8", "#333333", "#d62728"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), constrained_layout=True)
    for ax, (title, _, _), g in zip(axes, panels, grids):
        known = g["cost"] != -1
        img = np.where(known, 1, 0)
        img = np.where(g["cost"] == 2, 2, img)
        img = np.where((g["cost"] == 2) & foot, 3, img)
        share = ((g["cost"] == 2) & foot & known).sum() / max((foot & known).sum(), 1)
        ax.imshow(img[sl].T, origin="lower", cmap=cmap, vmin=0, vmax=3, interpolation="nearest",
                  extent=[0, img[sl].shape[0] * res, 0, img[sl].shape[1] * res])
        tt = tij - [sl[0].start, sl[1].start]
        inside = (tt[:, 0] >= 0) & (tt[:, 1] >= 0) & (tt[:, 0] < img[sl].shape[0]) & (tt[:, 1] < img[sl].shape[1])
        ax.plot((tt[inside, 0] + 0.5) * res, (tt[inside, 1] + 0.5) * res, ".", color="#1f77b4", ms=1)
        ax.set_title(f"{title}\nwhole sequence: driven path marked lethal {share:.1%}", fontsize=10)
        ax.set_xlabel("m")
    axes[0].set_ylabel("m")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ["#333333", "#d62728", "#1f77b4", "#e8e8e8"]]
    fig.legend(handles, ["lethal", "lethal on the driven path (false obstacle)", "trajectory", "known, traversable"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f"RELLIS {seq}: a person walking ahead of the vehicle (final map). Left and right look alike here; "
                 "they differ for people present now:\nkept as obstacles 12 % (left) vs 92-94 % (right) of GT person points",
                 y=1.12)
    out = f"{FIG}/fusion_dynamic_{seq}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    if sys.argv[1] == "water":
        water(sys.argv[2], sys.argv[3])
    else:
        dynamic(sys.argv[2], sys.argv[3], sys.argv[4])

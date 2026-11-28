"""Top-view comparison of a semantic voxel map with the GT voxel map: GT classes, predicted classes and where they
agree, each 2D cell showing its highest labelled voxel (only cells with both a prediction and a GT label are coloured
in the third panel).

Run:  python3 -I scripts/plot_semantic_maps.py <seq> <pred_prefix> <out.png> [--crop x0 x1 y0 y1]
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import rellis as R
from analyse_geometry import COLOURS
from evaluate_semantic import CLASS_IDS, gt_voxels, load_pred

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("pred")
ap.add_argument("out")
ap.add_argument("--crop", type=float, nargs=4)
ap.add_argument("--res", type=float, default=0.2)
a = ap.parse_args()


def unpack(k):
    return np.stack([(k >> 38) & 0x7FFFF, (k >> 19) & 0x7FFFF, k & 0x7FFFF], 1) - (1 << 18)


def top_view(keys, cls, lo, shape):
    ijk = unpack(keys)
    order = np.argsort(ijk[:, 2])  # highest voxel per column wins
    img = np.full(shape, -1, np.int64)
    ij = ijk[order, :2] - lo
    ok = np.all((ij >= 0) & (ij < shape), axis=1)
    img[ij[ok, 0], ij[ok, 1]] = cls[order][ok]
    return img


gk, gc = gt_voxels(a.seq, a.res)
pk, pc, _, _ = load_pred(a.pred, a.res)
_, gi, pi = np.intersect1d(gk, pk, assume_unique=True, return_indices=True)
ijk = unpack(pk)
lo, hi = ijk[:, :2].min(0) - 10, ijk[:, :2].max(0) + 10
if a.crop:
    lo = np.floor(np.array(a.crop)[[0, 2]] / a.res).astype(int)
    hi = np.floor(np.array(a.crop)[[1, 3]] / a.res).astype(int)
shape = tuple(hi - lo)
gt_img = top_view(gk, gc, lo, shape)
pr_img = top_view(pk, pc, lo, shape)
both_g = top_view(gk[gi], gc[gi], lo, shape)
both_p = top_view(pk[pi], pc[pi], lo, shape)

lut = np.ones((len(CLASS_IDS) + 1, 3))
for ci, cid in enumerate(CLASS_IDS):
    lut[ci] = np.array(COLOURS[int(cid)]) / 255


def rgb(img):
    out = lut[np.where(img >= 0, img, len(CLASS_IDS))]
    return np.transpose(out, (1, 0, 2))


agree = np.ones(shape + (3,))
m = (both_g >= 0) & (both_p >= 0)
agree[m & (both_g == both_p)] = (0.2, 0.6, 0.2)
grp = R.GROUP_OF[CLASS_IDS]
same_group = m & (both_g != both_p) & (grp[np.maximum(both_g, 0)] == grp[np.maximum(both_p, 0)])
agree[same_group] = (0.95, 0.75, 0.2)
agree[m & (both_g != both_p) & ~same_group] = (0.85, 0.1, 0.1)

ext = [lo[0] * a.res, hi[0] * a.res, lo[1] * a.res, hi[1] * a.res]
traj = R.read_poses(a.seq)[:, :3, 3]
fig, axs = plt.subplots(1, 3, figsize=(20, 7.5))
titles = ["GT voxel labels (all lidar points)", f"Prediction ({a.pred.split('/')[-1]})",
          "Agreement on voxels with both"]
for ax, img, t in zip(axs, [rgb(gt_img), rgb(pr_img), np.transpose(agree, (1, 0, 2))], titles):
    ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
    ax.plot(traj[:, 0], traj[:, 1], "k-", lw=0.6)
    ax.set_xlim(ext[:2])
    ax.set_ylim(ext[2:])
    ax.set_aspect("equal")
    ax.set_title(t)
    ax.set_xlabel("x [m]")
axs[0].set_ylabel("y [m]")
present = [cid for ci, cid in enumerate(CLASS_IDS) if (gt_img == ci).sum() > 30]
axs[0].legend(handles=[Patch(color=np.array(COLOURS[int(c)]) / 255, label=R.NAMES[int(c)]) for c in present],
              fontsize=8, ncol=2, loc="lower left")
axs[2].legend(handles=[Patch(color=(0.2, 0.6, 0.2), label="same class"),
                       Patch(color=(0.95, 0.75, 0.2), label="different class, same group"),
                       Patch(color=(0.85, 0.1, 0.1), label="different group")], fontsize=9, loc="lower left")
acc = float((both_g[m] == both_p[m]).mean())
fig.suptitle(f"Sequence {a.seq}: top view (highest labelled voxel per 0.2 m cell); top-voxel agreement {acc:.3f}")
plt.tight_layout()
plt.savefig(a.out, dpi=85)
print("wrote", a.out)

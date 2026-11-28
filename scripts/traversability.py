"""Optimisation C: traversability cost map from the step-5 geometry and the semantic classes.

Per 0.2 m cell: cost in [0, 1] (traversable), LETHAL, or UNKNOWN (no ground). Vehicle (options): height 2.0 m, ground
clearance 0.3 m, max slope 20 deg, max step 0.3 m (POLARIS-class ATV). The RELLIS Warthog is about 1.5 m high (lidar
1.4 m above the mapped ground), so use --vehicle-height 1.5 for RELLIS. Slope (over 1 m) and step (over 0.4 m) are
taken on the ground height median-filtered over --ground-smooth metres, since raw column minima are quantised to one
voxel and noisy.
  lethal  overhead clearance < vehicle height; slope or step too large; water; tree, pole, fence, log, person,
          vehicle, barrier, rubble, building, object above the ground clearance; bush higher than --max-bush
  cost    grass 0.1 (+0.2 if taller than the ground clearance), bush up to --max-bush 0.5, puddle 0.7, mud 0.6,
          dirt / asphalt / concrete 0; cells without a class: 0.2 if nothing above the ground clearance
  geometry-only baseline: lethal whenever something is higher than the ground clearance (classes ignored)

Evaluation without traversability labels:
  driven footprint  cells within --half-width of the trajectory were driven over, so they are traversable; the
                    share of them marked lethal is a false-obstacle rate
  reference         agreement with a map from the same geometry and rules but GT classes (<gt>.npz,
                    analyse_geometry.py --sem-source gt), isolating the effect of semantic errors

Run:  python3 -I scripts/traversability.py <pred_geometry> <gt_geometry> <out> [--seq S]
      (prefixes without .npz; writes <out>.png and <out>.json)
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy import ndimage

import rellis as R

UNKNOWN, LETHAL = -1.0, 2.0  # LETHAL is stored as a cost above 1 so it sorts after every traversable cost
NAME_COST = {"dirt": 0.0, "asphalt": 0.0, "concrete": 0.0, "grass": 0.1, "mud": 0.6, "puddle": 0.7}
NAME_LETHAL = {"water", "tree", "pole", "fence", "log", "person", "vehicle", "barrier", "rubble", "building", "object"}


def cost_map(g, a, use_classes=True):
    res = float(g["res"])
    ground = g["ground_z"]
    known = np.isfinite(ground)
    obst_h = np.nan_to_num(g["obstacle_h"])
    names = np.array([R.NAMES[int(c)] for c in g["class_ids"]] + ["none"])
    ocls = names[np.where(g["obstacle_cls"] >= 0, g["obstacle_cls"], len(names) - 1)]
    gcls = names[np.where(g["ground_cls"] >= 0, g["ground_cls"], len(names) - 1)]

    cost = np.full(ground.shape, 0.2)
    tall = obst_h > a.ground_clearance
    if use_classes:
        for n, c in NAME_COST.items():
            cost[gcls == n] = c
        cost[(ocls == "grass") & tall] = 0.3
        bush = ocls == "bush"
        cost[bush & (obst_h <= a.max_bush)] = 0.5
        lethal = (tall & np.isin(ocls, list(NAME_LETHAL))) | (bush & (obst_h > a.max_bush))
        lethal |= tall & (ocls == "none")  # unknown tall thing: be safe
        lethal |= np.isin(gcls, ["water"]) | np.isin(ocls, ["water"])
    else:
        lethal = tall.copy()

    # terrain: slope over 1 m and step over 0.4 m, on the median-filtered ground
    win = max(1, int(round(a.ground_smooth / res))) | 1
    z = ndimage.generic_filter(np.where(known, ground, np.nan), np.nanmedian, size=win, mode="nearest")
    z[~known] = np.nan
    k = max(1, int(round(1.0 / res)))
    dzx = np.abs(z[k:, :] - z[:-k, :]) / (k * res)
    dzy = np.abs(z[:, k:] - z[:, :-k]) / (k * res)
    slope = np.zeros_like(z)
    slope[:-k, :] = np.fmax(slope[:-k, :], np.nan_to_num(dzx))
    slope[:, :-k] = np.fmax(slope[:, :-k], np.nan_to_num(dzy))
    s2 = max(1, int(round(0.4 / res)))
    step = np.zeros_like(z)
    step[:-s2, :] = np.fmax(step[:-s2, :], np.nan_to_num(np.abs(z[s2:, :] - z[:-s2, :])))
    step[:, :-s2] = np.fmax(step[:, :-s2], np.nan_to_num(np.abs(z[:, s2:] - z[:, :-s2])))
    lethal |= slope > np.tan(np.radians(a.max_slope))
    lethal |= step > a.max_step
    # overhead
    lethal |= (g["clearance_kind"] == 1) & (np.nan_to_num(g["clearance"], nan=99) < a.vehicle_height)

    cost[lethal] = LETHAL
    cost[~known] = UNKNOWN
    return cost


def footprint(g, traj, half_width):
    """Cells within half_width of the driven trajectory."""
    res, lo = float(g["res"]), g["lo"]
    shape = g["ground_z"].shape
    mask = np.zeros(shape, bool)
    ij = np.floor(traj[:, :2] / res).astype(int) - lo[:2]
    ok = np.all((ij >= 0) & (ij < shape), axis=1)
    mask[ij[ok, 0], ij[ok, 1]] = True
    r = int(round(half_width / res))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return ndimage.binary_dilation(mask, structure=(xx ** 2 + yy ** 2 <= r * r))


def compare(cm, ref, mask):
    a, b = cm[mask], ref[mask]
    la, lb = a == LETHAL, b == LETHAL
    tp, fp, fn = (la & lb).sum(), (la & ~lb).sum(), (~la & lb).sum()
    return {"cells": int(mask.sum()), "lethal_agreement": float((la == lb).mean()),
            "lethal_precision": float(tp / max(tp + fp, 1)), "lethal_recall": float(tp / max(tp + fn, 1)),
            "lethal_frac": float(la.mean()), "ref_lethal_frac": float(lb.mean()),
            "cost_mae_both_traversable": float(np.abs(a[~la & ~lb] - b[~la & ~lb]).mean()) if (~la & ~lb).any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("gt")
    ap.add_argument("out")
    ap.add_argument("--seq", default="00000")
    ap.add_argument("--vehicle-height", type=float, default=2.0)
    ap.add_argument("--ground-clearance", type=float, default=0.3)
    ap.add_argument("--max-slope", type=float, default=20.0)
    ap.add_argument("--max-step", type=float, default=0.3)
    ap.add_argument("--max-bush", type=float, default=1.0)
    ap.add_argument("--ground-smooth", type=float, default=1.0)
    ap.add_argument("--half-width", type=float, default=0.7, help="half the vehicle track width [m]")
    a = ap.parse_args()

    gp, gg = np.load(a.pred + ".npz"), np.load(a.gt + ".npz")
    pred_sem, geom, ref = cost_map(gp, a), cost_map(gp, a, use_classes=False), cost_map(gg, a)
    known = (pred_sem != UNKNOWN) & (ref != UNKNOWN)
    corridor = known & ((gp["obstacle_cls"] >= 0) | (gp["ground_cls"] >= 0))  # cells the prediction has a class for
    out = {"all_known": {"semantic": compare(pred_sem, ref, known), "geometry_only": compare(geom, ref, known)},
           "semantic_corridor": {"semantic": compare(pred_sem, ref, corridor),
                                 "geometry_only": compare(geom, ref, corridor)}}
    traj = R.read_poses(a.seq)[:, :3, 3]
    foot = footprint(gp, traj, a.half_width) & known
    out["driven_footprint"] = {"cells": int(foot.sum())}
    for name, cm in [("semantic", pred_sem), ("geometry_only", geom), ("reference", ref)]:
        out["driven_footprint"][name + "_false_lethal"] = float((cm[foot] == LETHAL).mean())
    out["vehicle"] = {k: getattr(a, k) for k in ["vehicle_height", "ground_clearance", "max_slope", "max_step",
                                                 "max_bush", "ground_smooth", "half_width"]}
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    d = out["driven_footprint"]
    print(f"driven footprint ({d['cells']} cells) marked lethal: semantic {100 * d['semantic_false_lethal']:.1f}%, "
          f"geometry only {100 * d['geometry_only_false_lethal']:.1f}%, reference {100 * d['reference_false_lethal']:.1f}%")
    for scope in ["all_known", "semantic_corridor"]:
        for m, r in out[scope].items():
            print(f"{scope:18s} {m:14s} cells {r['cells']:8d}  lethal agreement {r['lethal_agreement']:.3f}  "
                  f"precision {r['lethal_precision']:.3f}  recall {r['lethal_recall']:.3f}  "
                  f"lethal {100 * r['lethal_frac']:.1f}% (ref {100 * r['ref_lethal_frac']:.1f}%)")

    res, lo = float(gp["res"]), gp["lo"]
    ny, nx = pred_sem.shape[1], pred_sem.shape[0]
    ext = [lo[0] * res, (lo[0] + nx) * res, lo[1] * res, (lo[1] + ny) * res]
    cmap = plt.get_cmap("YlGn_r").copy()
    fig, axs = plt.subplots(1, 3, figsize=(20, 7.5))
    for ax, cm, title in zip(axs, [geom, pred_sem, ref],
                             ["Geometry only (anything > 0.3 m is lethal)", "Semantic + geometry (prediction)",
                              "Reference (same rules, GT classes)"]):
        trav = np.where((cm >= 0) & (cm <= 1), cm, np.nan)
        ax.imshow(np.where(cm == UNKNOWN, 1.0, np.nan).T, origin="lower", extent=ext,
                  cmap=ListedColormap(["#e6e6e6"]), interpolation="nearest")
        im = ax.imshow(trav.T, origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.imshow(np.where(cm == LETHAL, 1.0, np.nan).T, origin="lower", extent=ext,
                  cmap=ListedColormap(["#b2182b"]), interpolation="nearest")
        ax.plot(traj[:, 0], traj[:, 1], "k-", lw=0.6)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x [m]")
    axs[0].set_ylabel("y [m]")
    fig.colorbar(im, ax=axs, shrink=0.6, label="traversal cost (red: lethal, grey: unknown)")
    plt.savefig(a.out + ".png", dpi=80, bbox_inches="tight")
    print("wrote", a.out + ".png")


if __name__ == "__main__":
    main()

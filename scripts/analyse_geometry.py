"""Step 5: per-column geometry of the voxel map: ground height, obstacle height above local ground and observed
overhead clearance, plus the semantic class of the ground and of the obstacles.

Inputs (same prefix):
  <prefix>_voxels.bin     export_voxels of the final .ohm (float32 x, y, z, p_occ for every observed voxel)
  <prefix>_semantic.bin   build_semantic_map labels (optional)

For every 2D cell (map resolution), with voxel states occupied / free / unknown:
  ground     lowest occupied voxel of the column. Rejected when more than --max-step away from the 10th percentile of
             the column minima within --ref-window (canopy over unseen ground, or multipath below ground); rejected
             cells are filled from observed neighbours within --fill-radius.
  overhead   an occupied voxel above the ground band with at least --min-gap of observed free voxels directly below
             it, i.e. a structure the vehicle could pass under (canopy, branches). Overhead clearance = height of the
             lowest overhead voxel above ground.
  obstacle   occupied voxels between ground + --ground-band and min(ground + --obstacle-top, lowest overhead voxel);
             obstacle height = their top - ground.
  clearance kind: 1 bounded (overhead found), 2 open (no overhead and at least --vehicle-height of observed free space
             above the ground-attached stack), 3 unobserved (neither).

--dynamic person,vehicle: occupied voxels whose class (from --sem-source) is one of these are treated as free before
the analysis. Moving objects (people walking ahead of the vehicle) leave trails of occupied voxels that free-space
rays clear only slowly; they are not static obstacles.
With --gt the ground and obstacle voxels are checked against the GT voxel labels (evaluate_semantic.gt_voxels).
Writes <out>.npz, <out>.json and <out>.png.
Run:  python3 -I scripts/analyse_geometry.py <prefix> <out> --seq 00000 [--last N] [--gt]
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage

import rellis as R
from evaluate_semantic import CLASS_IDS, REC, gt_voxels, pack

UNKNOWN, FREE, OCC = 0, 1, 2
# RELLIS colour map (RGB), from the benchmark config
COLOURS = {1: (108, 64, 20), 3: (0, 102, 0), 4: (0, 255, 0), 5: (0, 153, 153), 6: (0, 128, 255), 8: (255, 255, 0),
           9: (255, 0, 127), 10: (64, 64, 64), 12: (255, 0, 0), 15: (102, 0, 0), 17: (204, 153, 255),
           18: (102, 0, 204), 19: (255, 153, 204), 23: (170, 170, 170), 27: (41, 121, 255), 31: (134, 255, 239),
           33: (99, 66, 34), 34: (110, 22, 138)}


def load_grid(prefix, res, z_lo, z_hi):
    v = np.fromfile(prefix + "_voxels.bin", dtype=np.float32).reshape(-1, 4)
    k = np.floor(v[:, :3] / res).astype(np.int64)
    kz_lo, kz_hi = int(np.floor(z_lo / res)), int(np.floor(z_hi / res))
    keep = (k[:, 2] >= kz_lo) & (k[:, 2] <= kz_hi)
    k, p = k[keep], v[keep, 3]
    lo = k.min(0)
    lo[2] = kz_lo
    shape = k.max(0) - lo + 1
    shape[2] = kz_hi - kz_lo + 1
    state = np.zeros(shape, np.int8)
    state[tuple((k - lo).T)] = np.where(p >= 0.5, OCC, FREE)
    return state, lo


def load_gt_semantics(seq, res, lo, shape):
    """Same as load_semantics but from the GT voxel labels (for reference maps)."""
    sem = np.full(shape, -1, np.int8)
    gk, gc = gt_voxels(seq, res)
    k = np.stack([(gk >> 38) & 0x7FFFF, (gk >> 19) & 0x7FFFF, gk & 0x7FFFF], 1) - (1 << 18) - lo
    ok = np.all((k >= 0) & (k < shape), axis=1)
    sem[tuple(k[ok].T)] = gc[ok]
    return sem


def load_semantics(prefix, res, lo, shape):
    sem = np.full(shape, -1, np.int8)  # compact class of labelled voxels
    try:
        r = np.fromfile(prefix + "_semantic.bin", dtype=REC)
    except FileNotFoundError:
        return sem
    k = np.floor(r["xyz"] / res).astype(np.int64) - lo
    ok = np.all((k >= 0) & (k < shape), axis=1)
    sem[tuple(k[ok].T)] = r["count"][ok].argmax(1)
    return sem


def column_majority(sem, mask):
    """Majority compact class among labelled voxels where mask is set, per column (-1 if none)."""
    counts = np.zeros(sem.shape[:2] + (len(CLASS_IDS),), np.int32)
    ix, iy, iz = np.nonzero(mask & (sem >= 0))
    np.add.at(counts, (ix, iy, sem[ix, iy, iz]), 1)
    out = counts.argmax(2).astype(np.int8)
    out[counts.sum(2) == 0] = -1
    return out


def find_ground(occ, res, max_step, ref_window, fill_radius):
    has = occ.any(2)
    g_raw = np.where(has, occ.argmax(2), -1).astype(np.float64)
    win = int(round(ref_window / res)) | 1
    ref = ndimage.percentile_filter(np.where(has, g_raw, np.inf), 10, size=win)
    ref[~np.isfinite(ref)] = np.nan
    step = max_step / res
    observed = has & np.isfinite(ref) & (np.abs(g_raw - ref) <= step)
    ground = np.where(observed, g_raw, np.nan)
    rad = int(round(fill_radius / res))
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    disc = (xx ** 2 + yy ** 2 <= rad ** 2).astype(float)
    w = ndimage.convolve(observed.astype(float), disc, mode="constant")
    s = ndimage.convolve(np.nan_to_num(ground), disc, mode="constant")
    filled = np.where(observed, ground, np.where(w > 0.5, s / np.maximum(w, 1e-9), np.nan))
    gi = np.where(np.isfinite(filled), np.round(filled), -1).astype(np.int64)
    return gi, observed


def column_structure(state, gi, res, a):
    """Per column: lowest overhead voxel index (-1 none), obstacle top index (-1 none), clearance kind."""
    nx, ny, nz = state.shape
    band = int(np.ceil(a.ground_band / res))
    top = int(np.floor(a.obstacle_top / res))
    gap = int(np.ceil(a.min_gap / res))
    need_free = int(np.ceil(a.vehicle_height / res))
    overhead = np.full((nx, ny), -1, np.int64)
    obst_top = np.full((nx, ny), -1, np.int64)
    kind = np.zeros((nx, ny), np.int8)
    z = np.arange(nz)[None, :]
    for x in range(nx):  # one row at a time keeps memory small
        col, g = state[x], gi[x]
        valid = g >= 0
        above = z - g[:, None]
        occ = col == OCC
        free = col == FREE
        # index of the last non-free voxel at or below each z -> length of the free run directly below z
        last_nf = np.maximum.accumulate(np.where(~free, z, -1), axis=1)
        run_below = np.zeros_like(last_nf)
        run_below[:, 1:] = z[:, 1:] - 1 - last_nf[:, :-1]
        is_over = occ & (above > band) & (run_below >= gap) & valid[:, None]
        has_over = is_over.any(1)
        overhead[x] = np.where(has_over, np.argmax(is_over, axis=1), -1)
        limit = np.where(has_over, overhead[x], g + top + 1)
        obst = occ & (above > band) & (above <= top) & (z < limit[:, None]) & valid[:, None]
        has_obst = obst.any(1)
        obst_top[x] = np.where(has_obst, nz - 1 - np.argmax(obst[:, ::-1], axis=1), -1)
        # open: a run of >= vehicle height of observed free voxels above the ground-attached stack, no overhead
        stack_top = np.where(has_obst, obst_top[x], g + band)
        free_run_ok = free & (z > stack_top[:, None]) & (run_below + 1 >= need_free)
        kind[x] = np.where(~valid, 0, np.where(has_over, 1, np.where(free_run_ok.any(1), 2, 3)))
    return overhead, obst_top, kind


def gt_check(seq, res, lo, gi, obst_top, gi_observed, occ, z_band):
    """Fraction of ground / obstacle voxels whose GT voxel class falls in each navigation group."""
    gk, gc = gt_voxels(seq, res)
    grp_of = R.GROUP_OF[CLASS_IDS]  # compact -> group 1..4

    def composition(ix, iy, iz):
        keys = pack(np.stack([ix + lo[0], iy + lo[1], iz + lo[2]], 1))
        common, gi_idx, _ = np.intersect1d(gk, keys, return_indices=True)
        if len(common) == 0:
            return {}
        g = grp_of[gc[gi_idx]]
        return {"n": int(len(common)), **{R.GROUP_NAMES[k]: float((g == k).mean()) for k in range(1, 5)}}

    out = {}
    ix, iy = np.nonzero(gi_observed)
    out["ground_observed"] = composition(ix, iy, gi[ix, iy])
    ix, iy = np.nonzero(obst_top >= 0)
    # all obstacle voxels of those columns
    sel = [], [], []
    for x, y in zip(ix, iy):
        zs = np.flatnonzero(occ[x, y, gi[x, y] + z_band + 1:obst_top[x, y] + 1]) + gi[x, y] + z_band + 1
        sel[0].extend([x] * len(zs))
        sel[1].extend([y] * len(zs))
        sel[2].extend(zs.tolist())
    out["obstacle_voxels"] = composition(*[np.array(s, np.int64) for s in sel])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("out")
    ap.add_argument("--seq", default="00000")
    ap.add_argument("--last", type=int, default=-1, help="last frame used for the map (for the plotted path)")
    ap.add_argument("--res", type=float, default=0.2)
    ap.add_argument("--max-step", type=float, default=1.0)
    ap.add_argument("--ref-window", type=float, default=6.0)
    ap.add_argument("--fill-radius", type=float, default=3.0)
    ap.add_argument("--ground-band", type=float, default=0.3)
    ap.add_argument("--obstacle-top", type=float, default=3.0)
    ap.add_argument("--min-gap", type=float, default=0.6)
    ap.add_argument("--vehicle-height", type=float, default=2.0)
    ap.add_argument("--gt", action="store_true")
    ap.add_argument("--dynamic", default="", help="comma separated class names treated as moving (removed)")
    ap.add_argument("--sem-source", choices=["pred", "gt"], default="pred",
                    help="classes from the map's semantic layer (pred) or from the GT voxel labels (gt)")
    a = ap.parse_args()
    res = a.res

    traj = R.read_poses(a.seq)[:, :3, 3]
    if a.last >= 0:
        traj = traj[: a.last + 1]
    state, lo = load_grid(a.prefix, res, traj[:, 2].min() - 6.0, traj[:, 2].max() + 12.0)
    nx, ny, nz = state.shape
    occ = state == OCC
    sem = (load_semantics(a.prefix, res, lo, state.shape) if a.sem_source == "pred"
           else load_gt_semantics(a.seq, res, lo, state.shape))
    if a.dynamic:
        ids = [int(np.flatnonzero(CLASS_IDS == next(k for k, v in R.NAMES.items() if v == n))[0])
               for n in a.dynamic.split(",")]
        moving = (state == OCC) & np.isin(sem, ids)
        state[moving] = FREE
        sem[moving] = -1
        occ = state == OCC
        print(f"removed {moving.sum()} occupied voxels of moving classes {a.dynamic}")
    print(f"grid {nx} x {ny} x {nz}, occupied {occ.sum()}, free {(state == FREE).sum()}")

    gi, observed = find_ground(occ, res, a.max_step, a.ref_window, a.fill_radius)
    overhead, obst_top, kind = column_structure(state, gi, res, a)
    valid = gi >= 0
    ground_z = np.where(valid, (gi + lo[2] + 0.5) * res, np.nan)
    obstacle_h = np.where(obst_top >= 0, (obst_top - gi) * res, 0.0)
    obstacle_h[~valid] = np.nan
    clearance = np.where(overhead >= 0, (overhead - gi) * res, np.nan)

    z = np.arange(nz)[None, None, :]
    band = int(np.ceil(a.ground_band / res))
    rel = z - gi[:, :, None]
    ground_cls = column_majority(sem, occ & valid[:, :, None] & (rel >= -1) & (rel <= band))
    obst_cls = column_majority(sem, occ & (rel > band) & (z <= obst_top[:, :, None]))

    stats = {"cells_ground": int(valid.sum()), "cells_ground_observed": int(observed.sum()),
             "cells_obstacle": int((obst_top >= 0).sum()), "cells_overhead": int((kind == 1).sum()),
             "cells_open": int((kind == 2).sum()), "cells_unobserved_above": int((kind == 3).sum()),
             f"cells_overhead_below_{a.vehicle_height}m": int(((kind == 1) & (clearance < a.vehicle_height)).sum()),
             "occupied_voxels": int(occ.sum()), "free_voxels": int((state == FREE).sum())}
    if a.gt:
        stats["gt"] = gt_check(a.seq, res, lo, gi, obst_top, observed, occ, band)
    print(json.dumps(stats, indent=1))
    json.dump(stats, open(a.out + ".json", "w"), indent=1)
    np.savez_compressed(a.out + ".npz", lo=lo, res=res, ground_z=ground_z, ground_observed=observed,
                        obstacle_h=obstacle_h, obstacle_cls=obst_cls, ground_cls=ground_cls, clearance=clearance,
                        clearance_kind=kind, class_ids=CLASS_IDS)

    # --- figure ---
    ext = [lo[0] * res, (lo[0] + nx) * res, lo[1] * res, (lo[1] + ny) * res]
    fig, axs = plt.subplots(2, 2, figsize=(15, 13))
    z0 = traj[:, 2].mean()

    def show(ax, img, title, **kw):
        im = ax.imshow(img.T, origin="lower", extent=ext, interpolation="nearest", **kw)
        ax.plot(traj[:, 0], traj[:, 1], "r-", lw=0.8)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        return im

    im = show(axs[0, 0], ground_z - z0, "(a) Ground height (pale = filled, not observed)", cmap="terrain",
              vmin=-4, vmax=3)
    axs[0, 0].imshow(np.where(valid & ~observed, 1.0, np.nan).T, origin="lower", extent=ext,
                     cmap=ListedColormap(["white"]), alpha=0.45, interpolation="nearest")
    fig.colorbar(im, ax=axs[0, 0], shrink=0.7, label="m relative to mean vehicle height")
    im = show(axs[0, 1], np.where(obstacle_h > 0, obstacle_h, np.nan), "(b) Obstacle height above local ground",
              cmap="magma_r", vmin=0, vmax=a.obstacle_top)
    fig.colorbar(im, ax=axs[0, 1], shrink=0.7, label="m")
    show(axs[1, 0], np.where(kind == 2, 1.0, np.where(kind == 3, 0.0, np.nan)), "",
         cmap=ListedColormap(["#cfcfcf", "#d9ecff"]), vmin=0, vmax=1)
    im = show(axs[1, 0], clearance, "(c) Overhead clearance (blue: open sky, grey: not observed)",
              cmap="RdYlGn", vmin=0, vmax=6)
    fig.colorbar(im, ax=axs[1, 0], shrink=0.7, label="m from ground to lowest overhead structure")

    top_cls = np.where(obst_cls >= 0, obst_cls, ground_cls)
    rgb = np.ones((nx, ny, 3))
    for ci, cid in enumerate(CLASS_IDS):
        rgb[top_cls == ci] = np.array(COLOURS[int(cid)]) / 255
    axs[1, 1].imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", extent=ext, interpolation="nearest")
    axs[1, 1].plot(traj[:, 0], traj[:, 1], "r-", lw=0.8)
    axs[1, 1].set_aspect("equal")
    axs[1, 1].set_xlabel("x [m]")
    axs[1, 1].set_title("(d) Semantic top view (obstacle class, else ground class)")
    present = [cid for ci, cid in enumerate(CLASS_IDS) if (top_cls == ci).sum() > 50]
    axs[1, 1].legend(handles=[Patch(color=np.array(COLOURS[int(c)]) / 255, label=R.NAMES[int(c)]) for c in present],
                     loc="upper right", fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(a.out + ".png", dpi=80)
    print("wrote", a.out + ".png")


if __name__ == "__main__":
    main()

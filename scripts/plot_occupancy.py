"""Figures for step 1 (occupancy map): top-down height view, a vertical cross-section showing
occupied / free / unknown voxels, and a 3D view.

Run:  python3 -I scripts/plot_occupancy.py <prefix> <out.png>
      <prefix>_voxels.bin   from export_voxels  (float32 x, y, z, p_occupied; unobserved voxels absent)
      <prefix>_trajectory.txt from build_occupancy (frame x y z)
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

RES = 0.2  # map resolution used by build_occupancy


def main(prefix, out):
    v = np.fromfile(prefix + "_voxels.bin", dtype=np.float32).reshape(-1, 4)
    traj = np.loadtxt(prefix + "_trajectory.txt", ndmin=2)[:, 1:4]
    occ = v[v[:, 3] >= 0.5]
    print(f"voxels observed {len(v)}, occupied {len(occ)}, free {len(v) - len(occ)}")

    fig = plt.figure(figsize=(16, 11))

    # (a) top-down: highest occupied voxel per column, relative to the vehicle's mean height
    ax = fig.add_subplot(2, 2, 1)
    z0 = traj[:, 2].mean()
    ij = np.floor(occ[:, :2] / RES).astype(np.int64)
    lo = ij.min(0)
    shape = ij.max(0) - lo + 1
    top = np.full(shape, np.nan)
    order = np.argsort(occ[:, 2])  # later writes win -> max z per cell
    top[ij[order, 0] - lo[0], ij[order, 1] - lo[1]] = occ[order, 2] - z0
    ext = [lo[0] * RES, (lo[0] + shape[0]) * RES, lo[1] * RES, (lo[1] + shape[1]) * RES]
    im = ax.imshow(top.T, origin="lower", extent=ext, cmap="viridis", vmin=-3, vmax=8, interpolation="nearest")
    ax.plot(traj[:, 0], traj[:, 1], "r-", lw=1.5, label="vehicle path")
    ax.plot(*traj[0, :2], "wo", mec="k", ms=7, label="start")
    ax.set_title("(a) Top view: height of highest occupied voxel")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8, label="height above vehicle mean [m]")

    # (b) vertical slice through the path: the three voxel states
    ax = fig.add_subplot(2, 2, 2)
    k = len(traj) // 2
    y_cut = traj[k, 1]
    sl = v[np.abs(v[:, 1] - y_cut) < RES / 2]
    x_min, x_max = traj[k, 0] - 30, traj[k, 0] + 30
    z_min, z_max = traj[k, 2] - 4, traj[k, 2] + 12
    nx, nz = int((x_max - x_min) / RES), int((z_max - z_min) / RES)
    grid = np.zeros((nz, nx))  # 0 unknown, 1 free, 2 occupied
    xi = ((sl[:, 0] - x_min) / RES).astype(int)
    zi = ((sl[:, 2] - z_min) / RES).astype(int)
    ok = (xi >= 0) & (xi < nx) & (zi >= 0) & (zi < nz)
    grid[zi[ok], xi[ok]] = np.where(sl[ok, 3] >= 0.5, 2, 1)
    cmap = ListedColormap(["#9e9e9e", "#e8f1fb", "#1a1a1a"])
    ax.imshow(grid, origin="lower", extent=[x_min, x_max, z_min, z_max], cmap=cmap, vmin=0, vmax=2,
              interpolation="nearest")
    ax.plot(traj[k, 0], traj[k, 2], "r^", ms=10, label="lidar position")
    ax.set_title(f"(b) Vertical slice at y = {y_cut:.1f} m")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_aspect("equal")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#1a1a1a", label="occupied"), Patch(color="#e8f1fb", ec="k", label="free"),
                       Patch(color="#9e9e9e", label="unknown (never observed)"),
                       plt.Line2D([], [], color="r", marker="^", ls="", label="lidar position")],
              loc="upper right", fontsize=9)

    # (c) 3D view of occupied voxels around the mid-path point
    ax = fig.add_subplot(2, 1, 2, projection="3d")
    c = traj[k]
    near = occ[(np.abs(occ[:, 0] - c[0]) < 35) & (np.abs(occ[:, 1] - c[1]) < 35)]
    rng = np.random.default_rng(0)
    if len(near) > 150_000:
        near = near[rng.choice(len(near), 150_000, replace=False)]
    ax.scatter(near[:, 0], near[:, 1], near[:, 2], c=near[:, 2] - z0, cmap="viridis", vmin=-3, vmax=8, s=0.3,
               linewidths=0)
    seg = traj[np.linalg.norm(traj[:, :2] - c[:2], axis=1) < 35]
    ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], "r-", lw=2)
    ax.set_title("(c) 3D view of occupied voxels (70 m x 70 m around mid-path), red = path")
    ax.set_box_aspect((70, 70, 14))
    ax.view_init(elev=35, azim=-60)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")

    plt.tight_layout()
    plt.savefig(out, dpi=90)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

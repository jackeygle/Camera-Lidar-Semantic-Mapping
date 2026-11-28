"""Compare the C++ cost grid (build_costmap) with the Python reference (traversability.cost_map on the
analyse_geometry.py output) cell by cell, over the cells both cover.

Run:  python3 -I scripts/check_costmap_port.py <cpp_out.bin> <python_geometry_prefix> [--vehicle-height 1.5]
"""
import argparse

import numpy as np

import traversability as T

ap = argparse.ArgumentParser()
ap.add_argument("cpp")
ap.add_argument("geometry")
ap.add_argument("--vehicle-height", type=float, default=1.5)
a = ap.parse_args()

with open(a.cpp, "rb") as f:
    nx, ny, kx0, ky0 = np.frombuffer(f.read(16), np.int32)
    res = np.frombuffer(f.read(8), np.float64)[0]
    arrays = np.frombuffer(f.read(), np.float32).reshape(-1, ny, nx)[:4]
c_cost, c_ground = arrays[0].T, arrays[1].T  # -> [i (x), j (y)] like the Python grids

g = np.load(a.geometry + ".npz")
args = argparse.Namespace(vehicle_height=a.vehicle_height, ground_clearance=0.3, max_slope=20.0, max_step=0.3,
                          max_bush=1.0, ground_smooth=1.0)
p_cost = T.cost_map(g, args)
lo = g["lo"]
# overlap in global voxel indices
x0, y0 = max(kx0, lo[0]), max(ky0, lo[1])
x1, y1 = min(kx0 + nx, lo[0] + p_cost.shape[0]), min(ky0 + ny, lo[1] + p_cost.shape[1])
cc = c_cost[x0 - kx0:x1 - kx0, y0 - ky0:y1 - ky0]
pc = p_cost[x0 - lo[0]:x1 - lo[0], y0 - lo[1]:y1 - lo[1]]
cg = c_ground[x0 - kx0:x1 - kx0, y0 - ky0:y1 - ky0]
pg = g["ground_z"][x0 - lo[0]:x1 - lo[0], y0 - lo[1]:y1 - lo[1]]
known_c, known_p = cc != T.UNKNOWN, pc != T.UNKNOWN
both = known_c & known_p
print(f"cells: C++ known {known_c.sum()}, Python known {known_p.sum()}, both {both.sum()}, "
      f"known-mask agreement {(known_c == known_p).mean():.4f}")
lc, lp = cc[both] == T.LETHAL, pc[both] == T.LETHAL
print(f"lethal agreement {(lc == lp).mean():.4f}  (C++ lethal {lc.mean():.3f}, Python {lp.mean():.3f})")
trav = both.copy()
trav[both] = ~lc & ~lp
print(f"cost |diff| on cells traversable in both: mean {np.abs(cc[trav] - pc[trav]).mean():.4f}, "
      f"exact {np.mean(cc[trav] == pc[trav]):.4f}")
print(f"ground z |diff|: median {np.nanmedian(np.abs(cg - pg)):.3f} m, share within 0.1 m "
      f"{np.nanmean(np.abs(cg - pg) <= 0.1):.4f}")

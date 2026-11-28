"""Recover the fixed unit direction of every Ouster point index (131072 = 2048 columns x 64 rings, ring = idx % 64).

In the RELLIS-3D KITTI bins each index always has the same direction (verified: 0.000 deg spread across frames and
sequences), but no-return points are stored as (0, 0, 0). Taking the direction from frames where the index did
return lets the mapper treat upward no-return beams (sky) as free space up to max range.

Writes data/rellis/ouster_beam_dirs.bin (float32 x, y, z per index; (0,0,0) if never observed).
Run:  python3 -I scripts/make_beam_table.py
"""
import os

import numpy as np

import rellis as R

N = 64 * 2048
dirs = np.zeros((N, 3), np.float64)
have = np.zeros(N, bool)
for seq in ["00000", "00001", "00002", "00003", "00004"]:
    n = len(os.listdir(os.path.join(R.seq_dir(seq), "os1_cloud_node_kitti_bin")))
    for i in range(0, n, 25):
        p = R.read_scan(seq, i)[:, :3].astype(np.float64)
        r = np.linalg.norm(p, axis=1)
        new = (r > 0.5) & ~have
        dirs[new] = p[new] / r[new, None]
        have |= new
    print(f"after {seq}: {have.sum()} / {N} directions known")
    if have.all():
        break

# Fill any remaining index from its ring's elevation and the column azimuth of its neighbours in the same ring.
missing = np.flatnonzero(~have)
for idx in missing:
    ring, col = idx % 64, idx // 64
    for d in range(1, 2048):
        for c in ((col - d) % 2048, (col + d) % 2048):
            j = c * 64 + ring
            if have[j]:
                dirs[idx] = dirs[j]  # same elevation; azimuth off by d columns (rare, coarse)
                break
        else:
            continue
        break
el = np.degrees(np.arcsin(dirs[:, 2]))
print(f"filled {len(missing)} by neighbours; ring elevations {el[0]:.2f} .. {el[63]:.2f} deg")
out = os.path.join(R.DATA, "ouster_beam_dirs.bin")
dirs.astype(np.float32).tofile(out)
print("wrote", out)

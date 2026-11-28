"""Write data/rellis/<seq>/rsm_calib.txt for the C++ tools, from the same code the Python checks use:
  line 1: fx fy cx cy
  line 2: k1 k2 p1 p2 k3
  lines 3-6: 4x4 T with p_cam = T p_lidar (row-major)

Run:  python3 -I scripts/write_calib.py
"""
import os

import numpy as np

import rellis as R

for seq in sorted(s for s in os.listdir(R.DATA) if s.isdigit()):
    K, T = R.intrinsics(seq), R.lidar_to_camera(seq)
    with open(os.path.join(R.seq_dir(seq), "rsm_calib.txt"), "w") as f:
        f.write(f"{K[0, 0]:.6f} {K[1, 1]:.6f} {K[0, 2]:.6f} {K[1, 2]:.6f}\n")
        f.write(" ".join(f"{d:.6f}" for d in R.DIST) + "\n")
        for row in T:
            f.write(" ".join(f"{x:.9f}" for x in row) + "\n")
    print("wrote", seq)

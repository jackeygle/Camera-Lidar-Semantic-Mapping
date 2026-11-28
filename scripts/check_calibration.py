"""Verify the camera-lidar calibration convention: project GT-labelled lidar points into GT-labelled images
and measure label agreement for several candidate conventions. The right one should agree best.

Run:  python3 -I scripts/check_calibration.py
"""
import cv2
import numpy as np

import rellis as R

rng = np.random.default_rng(0)
VARIANTS = {
    "official: inv(T_yaml) + distortion": lambda s: (R.lidar_to_camera(s), R.DIST),
    "official, no distortion": lambda s: (R.lidar_to_camera(s), np.zeros(5)),
    "T_yaml not inverted": lambda s: (np.linalg.inv(R.lidar_to_camera(s)), R.DIST),
}

for seq in ["00000", "00002", "00004"]:
    K = R.intrinsics(seq)
    labs = R.image_files(seq, "pylon_camera_node_label_id")
    frames = rng.choice(sorted(labs), 15, replace=False)
    print(f"seq {seq}")
    for name, make in VARIANTS.items():
        T, dist = make(seq)
        agree = total = 0
        for i in frames:
            pts = R.read_scan(seq, i)[:, :3]
            gt3 = R.read_point_labels(seq, i)
            img = cv2.imread(labs[i], cv2.IMREAD_UNCHANGED)
            uv, z, ok = R.project(pts.astype(np.float64), K, T, dist)
            ok &= (gt3 != 0) & (np.linalg.norm(pts, axis=1) > 0.5)
            u, v = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
            agree += (img[v, u] == gt3[ok]).sum()
            total += ok.sum()
        print(f"  {name:38s} points {total:8d}  agreement {agree / max(total, 1):.3f}")

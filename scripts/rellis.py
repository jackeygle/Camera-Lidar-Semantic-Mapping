"""Shared Python helpers for RELLIS-3D (calibration, file lookup, label groups)."""
import os

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

DATA = "/scratch/work/zhangx29/rellis_semantic_mapping/data/rellis"
IMG_W, IMG_H = 1920, 1200
# plumb_bob distortion of the Basler camera; not shipped with the data, taken from
# third_party/RELLIS-3D/utils/lidar2img.ipynb
DIST = np.array([-0.134313, -0.025905, 0.002181, 0.00084, 0.0])

NAMES = {0: "void", 1: "dirt", 3: "grass", 4: "tree", 5: "pole", 6: "water", 7: "sky", 8: "vehicle",
         9: "object", 10: "asphalt", 12: "building", 15: "log", 17: "person", 18: "fence", 19: "bush",
         23: "concrete", 27: "barrier", 31: "puddle", 33: "mud", 34: "rubble"}

# The four navigation groups named in the thesis abstract. sky/void are not mapped.
GROUPS = {"ground": [1, 3, 10, 23, 33], "vegetation": [4, 19], "water": [6, 31],
          "obstacle": [5, 8, 9, 12, 15, 17, 18, 27, 34]}
GROUP_OF = np.zeros(256, np.uint8)  # 0 = ignore
for gi, (g, ids) in enumerate(GROUPS.items(), start=1):
    GROUP_OF[ids] = gi
GROUP_NAMES = ["ignore"] + list(GROUPS)


def seq_dir(seq):
    return os.path.join(DATA, seq)


def intrinsics(seq):
    fx, fy, cx, cy = np.loadtxt(os.path.join(seq_dir(seq), "camera_info.txt"))
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def lidar_to_camera(seq):
    """4x4 T with p_cam = T @ p_lidar. transforms.yaml stores the inverse (camera pose in the lidar frame)."""
    d = yaml.safe_load(open(os.path.join(seq_dir(seq), "transforms.yaml")))["os1_cloud_node-pylon_camera_node"]
    q, t = d["q"], d["t"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    T[:3, 3] = [t["x"], t["y"], t["z"]]
    return np.linalg.inv(T)


def read_scan(seq, i):
    return np.fromfile(os.path.join(seq_dir(seq), "os1_cloud_node_kitti_bin", f"{i:06d}.bin"),
                       dtype=np.float32).reshape(-1, 4)


def read_point_labels(seq, i):
    return (np.fromfile(os.path.join(seq_dir(seq), "os1_cloud_node_semantickitti_label_id", f"{i:06d}.label"),
                        dtype=np.uint32) & 0xFFFF).astype(np.uint16)


def image_files(seq, sub):
    """{frame index: filename} for pylon_camera_node or pylon_camera_node_label_id."""
    out = {}
    for f in os.listdir(os.path.join(seq_dir(seq), sub)):
        if f.startswith("frame"):
            out[int(f[5:11])] = os.path.join(seq_dir(seq), sub, f)
    return out


def read_poses(seq):
    m = np.loadtxt(os.path.join(seq_dir(seq), "poses.txt"))
    P = np.tile(np.eye(4), (len(m), 1, 1))
    P[:, :3, :] = m.reshape(-1, 3, 4)
    return P


def project(pts_lidar, K, T, dist=DIST):
    """Project Nx3 lidar points. Returns pixel uv (Nx2 float), camera depth z (N), in-image mask."""
    pc = pts_lidar @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    x, y = pc[:, 0] / np.maximum(z, 1e-6), pc[:, 1] / np.maximum(z, 1e-6)
    k1, k2, p1, p2, k3 = dist
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    u = K[0, 0] * xd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    # |x|,|y| bound keeps the polynomial distortion model in its valid range
    ok = (z > 0.5) & (np.abs(x) < 1.0) & (np.abs(y) < 1.0) & (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
    return np.stack([u, v], 1), z, ok

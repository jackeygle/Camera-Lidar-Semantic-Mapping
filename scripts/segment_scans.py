"""LiDAR semantic segmentation of every Ouster scan with the RELLIS-trained SalsaNext released with the dataset
(third_party/RELLIS-3D/benchmarks/SalsaNext, weights data/models/salsanext_rellis/SalsaNext_valid_best).

Writes, per scan, <seq>/os1_cloud_node_salsanext/NNNNNN.label (uint32 RELLIS id per point, like the GT labels) and
NNNNNN.conf (uint8, 255 * softmax probability of the predicted class at the point's range-image pixel).

Same projection as the training code (common/laserscan.py): spherical 64 x 2048 range image, fov +-22.5 deg, channels
range, x, y, z, remission normalised with the training statistics, farther points written first; KNN post-processing
maps pixel classes back to points. The network has 15 outputs; output 0 merges void, dirt, sky, object, asphalt and
building and is written as 0 (ignored by the mapper).
Caveat: RELLIS point-cloud splits are random frames from all sequences, so the network saw frames of every sequence.

Run (GPU):  python3 scripts/segment_scans.py <seq>
"""
import argparse
import importlib.util
import os
import sys
import time
import types

import numpy as np
import torch
import yaml

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping"
SALSA = os.path.join(ROOT, "third_party/RELLIS-3D/benchmarks/SalsaNext/train/tasks/semantic")
MODEL_DIR = os.path.join(ROOT, "data/models/salsanext_rellis")
OUT2ID = np.array([0, 3, 4, 5, 6, 8, 15, 17, 18, 19, 23, 27, 31, 33, 34], np.uint32)  # data_cfg learning_map_inv


def load_module(name, path):
    # SalsaNext.py imports `imp` (removed in Python 3.12) and its package's __init__; neither is used.
    sys.modules.setdefault("imp", types.ModuleType("imp"))
    sys.modules.setdefault("__init__", types.ModuleType("__init__"))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def project(points, remission, sensor):
    """Range-image projection identical to common/laserscan.py do_range_projection."""
    H, W = sensor["img_prop"]["height"], sensor["img_prop"]["width"]
    fov_up, fov_down = sensor["fov_up"] / 180.0 * np.pi, sensor["fov_down"] / 180.0 * np.pi
    fov = abs(fov_down) + abs(fov_up)
    depth = np.linalg.norm(points, 2, axis=1)
    depth[depth == 0] = 1e-4
    yaw = -np.arctan2(points[:, 1], points[:, 0])
    pitch = np.arcsin(points[:, 2] / depth)
    px = np.clip(np.floor(0.5 * (yaw / np.pi + 1.0) * W), 0, W - 1).astype(np.int64)
    py = np.clip(np.floor((1.0 - (pitch + abs(fov_down)) / fov) * H), 0, H - 1).astype(np.int64)
    order = np.argsort(depth)[::-1]
    proj_range = np.full((H, W), -1, np.float32)
    proj_xyz = np.full((H, W, 3), -1, np.float32)
    proj_rem = np.full((H, W), -1, np.float32)
    proj_idx = np.full((H, W), -1, np.int32)
    proj_range[py[order], px[order]] = depth[order]
    proj_xyz[py[order], px[order]] = points[order]
    proj_rem[py[order], px[order]] = remission[order]
    proj_idx[py[order], px[order]] = order
    mask = (proj_idx > 0).astype(np.float32)  # as in the training code
    mean = np.array(sensor["img_means"], np.float32)[:, None, None]
    std = np.array(sensor["img_stds"], np.float32)[:, None, None]
    proj = np.concatenate([proj_range[None], proj_xyz.transpose(2, 0, 1), proj_rem[None]])
    proj = (proj - mean) / std * mask
    return proj, px, py, proj_range, depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    arch = yaml.safe_load(open(os.path.join(MODEL_DIR, "arch_cfg.yaml")))
    sensor = arch["dataset"]["sensor"]
    salsa = load_module("salsanext_model", os.path.join(SALSA, "modules/SalsaNext.py"))
    knn_mod = load_module("salsanext_knn", os.path.join(SALSA, "postproc/KNN.py"))
    dev = torch.device("cuda")
    model = salsa.SalsaNext(len(OUT2ID))
    state = torch.load(os.path.join(MODEL_DIR, "SalsaNext_valid_best"), map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model = model.to(dev).eval()
    knn = knn_mod.KNN(arch["post"]["KNN"]["params"], len(OUT2ID)).to(dev)

    seq_dir = os.path.join(ROOT, "data/rellis", a.seq)
    src = os.path.join(seq_dir, "os1_cloud_node_kitti_bin")
    dst = os.path.join(seq_dir, "os1_cloud_node_salsanext")
    os.makedirs(dst, exist_ok=True)
    names = sorted(f[:-4] for f in os.listdir(src) if f.endswith(".bin"))
    names = [n for n in names if not os.path.exists(os.path.join(dst, n + ".conf"))]
    if a.limit:
        names = names[: a.limit]
    print(f"seq {a.seq}: {len(names)} scans")
    t0 = time.time()
    with torch.no_grad():
        for k, n in enumerate(names):
            scan = np.fromfile(os.path.join(src, n + ".bin"), dtype=np.float32).reshape(-1, 4)
            proj, px, py, proj_range, depth = project(scan[:, :3], scan[:, 3], sensor)
            x = torch.from_numpy(proj)[None].to(dev)
            prob = torch.softmax(model(x), dim=1)[0]  # (C, H, W)
            conf_img, arg_img = prob.max(0)
            px_t, py_t = torch.from_numpy(px).to(dev), torch.from_numpy(py).to(dev)
            labels = knn(torch.from_numpy(proj_range).to(dev), torch.from_numpy(depth).to(dev), arg_img, px_t, py_t)
            conf = conf_img[py_t, px_t]
            OUT2ID[labels.cpu().numpy().astype(np.int64)].tofile(os.path.join(dst, n + ".label"))
            np.round(255 * conf.cpu().numpy()).astype(np.uint8).tofile(os.path.join(dst, n + ".conf"))
            if k % 500 == 0:
                print(f"  {k + 1} / {len(names)}  {time.time() - t0:.0f} s", flush=True)
    print(f"done {len(names)} scans in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

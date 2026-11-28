"""Why is the GT water of a held-out segment not mapped? Project its GT water voxels into the camera frames.

For every frame first..last: GT water/puddle voxels (3D labels) within 2-30 m that project into the image and are not
behind the frame's lidar surface (coarse z-buffer). At those pixels, count the class of each label image tag given.
Also the distance to the camera and the frames where the water is seen; saves a montage of the frames with the most
visible water: image | each label tag (water pixels highlighted), GT water voxels as dots.
Run:  python3 scripts/inspect_water.py <seq> <first> <last> <out prefix> <label tag>...
"""
import collections
import os
import sys

import cv2
import numpy as np
from scipy import ndimage

import rellis as R
from evaluate_semantic import CLASS_IDS, gt_voxels
from water_views import load_calib, project

seq, first, last, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
tags = sys.argv[5:]
res = 0.2
gk, gc = gt_voxels(seq, res)
wid = [list(CLASS_IDS).index(6), list(CLASS_IDS).index(31)]
sel = np.isin(gc, wid)
keys, cls = gk[sel], CLASS_IDS[gc[sel]]
vox = np.stack([(keys >> 38) & 0x7FFFF, (keys >> 19) & 0x7FFFF, keys & 0x7FFFF], 1).astype(np.int64) - (1 << 18)
centres = (vox + 0.5) * res
print(seq, "GT water voxels", len(keys), "classes", dict(zip(*np.unique(cls, return_counts=True))))
K, D, T = load_calib(seq)
poses = R.read_poses(seq)
dirs = {t: os.path.join(R.seq_dir(seq), "pylon_camera_node" if t == "image" else f"pylon_camera_node_label_{t}") for t in ["image"] + tags}
files = {t: {int(f[5:11]): os.path.join(d, f) for f in os.listdir(d) if f.startswith("frame")} for t, d in dirs.items()}
hits = {t: collections.Counter() for t in tags}
dist, seen_frames, best = [], [], []
H, W = 1200, 1920
for i in range(first, min(last, len(poses) - 1) + 1):
    if i not in files["image"]:
        continue
    P = poses[i]
    lid = (centres - P[:3, 3]) @ P[:3, :3]
    pc = lid @ T[:3, :3].T + T[:3, 3]
    r = np.linalg.norm(pc, axis=1)
    ok = (pc[:, 2] > 1) & (r >= 2) & (r <= 30)
    if not ok.any():
        continue
    u, v = project(pc[ok], K, D)
    inim = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not inim.any():
        continue
    idx = np.flatnonzero(ok)[inim]
    u, v, z = u[inim], v[inim], pc[idx, 2]
    pts = R.read_scan(seq, i)[:, :3].astype(np.float64)
    pts = pts[np.sum(pts ** 2, 1) > 4]
    sc = pts @ T[:3, :3].T + T[:3, 3]
    sc = sc[sc[:, 2] > 1]
    su, sv = project(sc, K, D)
    m = (su >= 0) & (su < W) & (sv >= 0) & (sv < H)
    zb = np.full((H // 16 + 1, W // 16 + 1), np.inf)
    np.minimum.at(zb, ((sv[m] / 16).astype(int), (su[m] / 16).astype(int)), sc[m, 2])
    vis = z <= ndimage.minimum_filter(zb, size=3)[(v / 16).astype(int), (u / 16).astype(int)] + 0.5 + 0.1 * z
    if not vis.any():
        continue
    u, v, idx = u[vis], v[vis], idx[vis]
    seen_frames.append(i)
    dist += list(r[idx])
    for t in tags:
        if i in files[t]:
            lab = cv2.imread(files[t][i], cv2.IMREAD_UNCHANGED)
            for c, n in zip(*np.unique(lab[v.astype(int), u.astype(int)], return_counts=True)):
                hits[t][R.NAMES.get(int(c), str(c))] += int(n)
    best.append((len(idx), i, u, v))
print("frames with visible GT water:", len(seen_frames), (seen_frames[0], seen_frames[-1]) if seen_frames else "")
if dist:
    print("camera distance of visible water voxels: median %.1f m, 10-90%% %.1f-%.1f m" % (np.median(dist), *np.percentile(dist, [10, 90])))
for t in tags:
    tot = sum(hits[t].values())
    print(f"  {t:12s} labels at the visible water voxels:", {k: f"{v / tot:.0%}" for k, v in hits[t].most_common(6)} if tot else "none")
best.sort(key=lambda b: -b[0])
panels = []
for n, i, u, v in best[:: max(1, len(best) // 4)][:4]:
    row = []
    for t in ["image"] + tags:
        if i not in files[t]:
            row.append(np.zeros((300, 480, 3), np.uint8))
            continue
        if t == "image":
            im = cv2.imread(files[t][i])
        else:
            lab = cv2.imread(files[t][i], cv2.IMREAD_UNCHANGED)
            im = cv2.imread(files["image"][i])
            water = np.isin(lab, [6, 31])
            im[water] = (0.4 * im[water] + 0.6 * np.array([255, 120, 0])).astype(np.uint8)
        for a, b in zip(u.astype(int), v.astype(int)):
            cv2.circle(im, (a, b), 6, (0, 0, 255), -1)
        cv2.putText(im, f"{t} frame {i}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
        row.append(cv2.resize(im, (480, 300), interpolation=cv2.INTER_AREA))
    panels.append(np.hstack(row))
if panels:
    cv2.imwrite(out + ".png", np.vstack(panels))
    print("montage:", out + ".png (red dots: GT water voxels; orange: label says water)")

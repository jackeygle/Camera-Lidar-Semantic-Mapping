"""Where do image->lidar label transfer errors come from? For a sample of labelled frames, project every lidar point
into the label image and classify each disagreement (image class != the point's 3D GT class):

  occlusion   a nearer lidar point projects within --win px and its GT class equals the image class
              (the camera sees a foreground object where the lidar point lies behind it)
  boundary    the image label changes within --win px (edge misalignment: calibration, sync, annotation)
  interior    neither: the 2D and 3D annotators disagree inside a region (e.g. grass vs bush)

Run:  python3 -I scripts/analyse_label_errors.py [--seqs 00000 00001 ...] [--frames 20] [--win 6]
"""
import argparse
import json

import cv2
import numpy as np

import rellis as R

ap = argparse.ArgumentParser()
ap.add_argument("--seqs", nargs="+", default=["00000", "00001", "00002", "00003", "00004"])
ap.add_argument("--frames", type=int, default=20)
ap.add_argument("--win", type=int, default=6)
ap.add_argument("--depth-gap", type=float, default=0.5)
ap.add_argument("--json")
a = ap.parse_args()

rng = np.random.default_rng(0)
tot = {"points": 0, "wrong": 0, "occlusion": 0, "boundary": 0, "interior": 0, "g_wrong": 0, "g_occlusion": 0,
       "g_boundary": 0, "g_interior": 0}
for seq in a.seqs:
    K, T = R.intrinsics(seq), R.lidar_to_camera(seq)
    labs = R.image_files(seq, "pylon_camera_node_label_id")
    for i in rng.choice(sorted(labs), a.frames, replace=False):
        pts = R.read_scan(seq, i)[:, :3].astype(np.float64)
        gt = R.read_point_labels(seq, i)
        img = cv2.imread(labs[i], cv2.IMREAD_UNCHANGED)
        r = np.linalg.norm(pts, axis=1)
        uv, z, ok = R.project(pts, K, T)
        ok &= r >= 2.0
        u, v, zz, g = uv[ok, 0].astype(int), uv[ok, 1].astype(int), z[ok], gt[ok]
        lab = img[v, u]
        valid = (r[ok] <= 30) & (g != 0) & (lab != 0)
        wrong = valid & (lab != g)
        gwrong = valid & (R.GROUP_OF[lab] != R.GROUP_OF[g]) & (R.GROUP_OF[lab] > 0) & (R.GROUP_OF[g] > 0)
        # label boundary map
        k = np.ones((2 * a.win + 1, 2 * a.win + 1), np.uint8)
        edge = (cv2.dilate(img, k) != cv2.erode(img, k))[v, u]
        # occlusion explanation: bucket points into win-sized pixel cells, compare with points in 3x3 cells
        cell = np.stack([u // a.win, v // a.win], 1)
        cid = cell[:, 0] * 10000 + cell[:, 1]
        order = np.argsort(cid)
        cid_s = cid[order]
        occl = np.zeros(len(u), bool)
        for idx in np.flatnonzero(wrong | gwrong):
            found = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    c = cid[idx] + dx * 10000 + dy
                    lo, hi = np.searchsorted(cid_s, c), np.searchsorted(cid_s, c, side="right")
                    nb = order[lo:hi]
                    nb = nb[(zz[nb] < zz[idx] - a.depth_gap) & (g[nb] == lab[idx])]
                    if len(nb):
                        found = True
                        break
                if found:
                    break
            occl[idx] = found
        tot["points"] += int(valid.sum())
        for pre, w in [("", wrong), ("g_", gwrong)]:
            tot[pre + "wrong"] += int(w.sum())
            tot[pre + "occlusion"] += int((w & occl).sum())
            tot[pre + "boundary"] += int((w & ~occl & edge).sum())
            tot[pre + "interior"] += int((w & ~occl & ~edge).sum())

print(f"points {tot['points']}")
for pre, name in [("", "fine classes"), ("g_", "4 groups")]:
    w = tot[pre + "wrong"]
    print(f"{name:12s}: error rate {w / tot['points']:.3f};  of the errors: occlusion {tot[pre + 'occlusion'] / w:.3f}, "
          f"boundary {tot[pre + 'boundary'] / w:.3f}, interior {tot[pre + 'interior'] / w:.3f}")
if a.json:
    json.dump(tot, open(a.json, "w"), indent=1)

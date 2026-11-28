"""Summarise step 5 (geometry) over the test sequences and the sky-ray ablation on 00000.

Reads outputs/full/pipeline/<seq>/full_sky*_geometry.json (analyse_geometry.py) and *_voxels.bin, writes
outputs/full/summary/geometry_table.md and geometry.json.
Run:  python3 -I scripts/summarise_geometry.py
"""
import json
import os

import numpy as np

from evaluate_semantic import gt_voxels, pack

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping/outputs/full"
TESTS = ["00000", "00002", "00003", "00004"]


def occupied_precision(seq, prefix):
    """Occupied voxels and the fraction of them containing GT-labelled lidar points (a real surface)."""
    v = np.fromfile(prefix + "_voxels.bin", dtype=np.float32).reshape(-1, 4)
    occ = np.unique(pack(np.floor(v[v[:, 3] >= 0.5, :3] / 0.2)))
    gk, _ = gt_voxels(seq, 0.2)
    return int(len(occ)), float(len(np.intersect1d(occ, gk, assume_unique=True)) / max(len(occ), 1))


rows = []
for seq, run in [(s, "full_sky1") for s in TESTS] + [("00000", "full_sky0"), ("00000", "full_sky2")]:
    prefix = os.path.join(ROOT, "pipeline", seq, run)
    if not os.path.exists(prefix + "_geometry.json"):
        print("missing", prefix)
        continue
    g = json.load(open(prefix + "_geometry.json"))
    n_occ, prec = occupied_precision(seq, prefix)
    g.update({"seq": seq, "run": run, "occupied": n_occ, "occupied_in_gt": prec})
    rows.append(g)

os.makedirs(os.path.join(ROOT, "summary"), exist_ok=True)
json.dump(rows, open(os.path.join(ROOT, "summary", "geometry.json"), "w"), indent=1)
with open(os.path.join(ROOT, "summary", "geometry_table.md"), "w") as f:
    f.write("Cells are 0.2 m x 0.2 m. Ground/obstacle composition = share of those voxels whose GT label falls in each "
            "navigation group. Occupied-in-GT = occupied voxels containing GT-labelled lidar points.\n\n")
    f.write("| Seq | Sky rays | Ground cells (observed) | Obstacle cells | Overhead cells (< 2 m) | Open sky cells | "
            "Unobserved above | Ground voxels: ground / veg. | Obstacle voxels: veg. / obstacle | Occupied voxels | "
            "Occupied in GT |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for g in rows:
        gg, go = g["gt"]["ground_observed"], g["gt"]["obstacle_voxels"]
        sky = {"full_sky0": "off", "full_sky1": "free, keep occupied", "full_sky2": "free, erode"}[g["run"]]
        f.write(f"| {g['seq']} | {sky} | {g['cells_ground']:,} ({g['cells_ground_observed']:,}) | "
                f"{g['cells_obstacle']:,} | {g['cells_overhead']:,} ({g['cells_overhead_below_2.0m']:,}) | "
                f"{g['cells_open']:,} | {g['cells_unobserved_above']:,} | {gg['ground']:.2f} / {gg['vegetation']:.2f} | "
                f"{go['vegetation']:.2f} / {go['obstacle']:.2f} | {g['occupied']:,} | {g['occupied_in_gt']:.3f} |\n")
print(open(os.path.join(ROOT, "summary", "geometry_table.md")).read())

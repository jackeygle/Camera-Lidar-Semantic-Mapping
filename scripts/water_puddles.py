"""Water cell and per-puddle scores of cost grids, without the height statistics of water_flat.py.
Run:  python3 scripts/water_puddles.py <seq> <costmap.bin> [<seq> <costmap.bin> ...]"""
import sys

from eval_costmap import read_costmap
from water_flat import gt_grid, score

a = sys.argv[1:]
tot = {}
for seq, cost in zip(a[::2], a[1::2]):
    g = read_costmap(cost)
    known, gt = g["cost"] != -1, gt_grid(seq, g)
    for name, p in [("camera", g["water"] == 1), ("camera+dark", g["water"] >= 1)]:
        r = score(p, gt, known)
        print(seq, f"{name:12s} GT cells {r['tp'] + r['fn']}, IoU {r['tp'] / max(r['tp'] + r['fp'] + r['fn'], 1):.3f} "
              f"P {r['tp'] / max(r['tp'] + r['fp'], 1):.3f} R {r['tp'] / max(r['tp'] + r['fn'], 1):.3f} | puddles "
              f"{r['found']}/{r['puddles']}, false regions {r['false_regions']}/{r['pred_regions']}")
        t = tot.setdefault(name, dict.fromkeys(r, 0))
        for k in r:
            t[k] += r[k]
for name, r in tot.items():
    print(f"pooled {name:12s} IoU {r['tp'] / max(r['tp'] + r['fp'] + r['fn'], 1):.3f} P {r['tp'] / max(r['tp'] + r['fp'], 1):.3f} "
          f"R {r['tp'] / max(r['tp'] + r['fn'], 1):.3f} | puddles {r['found']}/{r['puddles']}, false regions "
          f"{r['false_regions']}/{r['pred_regions']}")

"""Drop predicted water regions smaller than a minimum size (cells, regions joined across gaps up to 0.4 m); per-puddle
and cell scores pooled over cost grids. Run:  python3 scripts/water_size.py <seq> <costmap.bin> [...]"""
import sys

import numpy as np
from scipy import ndimage

from eval_costmap import read_costmap
from water_flat import gt_grid, score

a = sys.argv[1:]
grids = [(s, read_costmap(c)) for s, c in zip(a[::2], a[1::2])]
grids = [(s, g, g["cost"] != -1, gt_grid(s, g)) for s, g in grids]
for name, sel in [("camera+dark", lambda g: g["water"] >= 1)]:
    for m in (0, 3, 5, 8, 10, 15, 20, 30):
        tot, seqs = None, []
        for s, g, known, gt in grids:
            p = sel(g) & known
            lab, n = ndimage.label(ndimage.binary_dilation(p, iterations=2))
            sizes = np.bincount(lab[p], minlength=n + 1)
            keep = p & (sizes[lab] >= m)
            r = score(keep, gt, known)
            seqs.append(f"{s}: {r['found']}/{r['puddles']} false {r['false_regions']}/{r['pred_regions']}")
            tot = r if tot is None else {k: tot[k] + r[k] for k in r}
        print(f"min {m:3d} cells | IoU {tot['tp'] / max(tot['tp'] + tot['fp'] + tot['fn'], 1):.3f} "
              f"P {tot['tp'] / max(tot['tp'] + tot['fp'], 1):.3f} R {tot['tp'] / max(tot['tp'] + tot['fn'], 1):.3f} | puddles "
              f"{tot['found']}/{tot['puddles']} false {tot['false_regions']}/{tot['pred_regions']} | " + "; ".join(seqs), flush=True)

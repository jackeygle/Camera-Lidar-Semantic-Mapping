"""Visual check of the unified 9-class labels: image | label for a few samples per dataset.
Run:  python3 -I scripts/plot_seg_samples.py <out.png>"""
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

L = "/scratch/work/zhangx29/rellis_semantic_mapping/data/segdata/lists"
NAMES = ["ignore", "ground", "grass", "mud", "water", "bush", "tree", "obstacle", "dynamic", "sky"]
COL = np.array([[0, 0, 0], [140, 100, 60], [80, 200, 80], [110, 70, 30], [40, 120, 255], [230, 150, 210],
                [20, 110, 20], [220, 40, 40], [255, 220, 0], [150, 200, 255]], np.uint8)
rows = []
for ds in ["rellis_train", "rugd_train", "goose_test"]:
    lines = open(f"{L}/{ds}.txt").read().split("\n")[:-1]
    for k in [len(lines) // 3, 2 * len(lines) // 3]:
        img, lab = lines[k].split()
        rows.append((ds, cv2.imread(img)[:, :, ::-1], cv2.imread(lab, cv2.IMREAD_UNCHANGED)))
fig, axs = plt.subplots(len(rows), 2, figsize=(11, 3.2 * len(rows)))
for (ds, im, lab), ax in zip(rows, axs):
    ax[0].imshow(im)
    ax[1].imshow(COL[lab])
    ax[0].set_ylabel(ds)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
fig.legend([Patch(color=c / 255) for c in COL], NAMES, loc="lower center", ncol=10, frameon=False)
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig(sys.argv[1], dpi=70)

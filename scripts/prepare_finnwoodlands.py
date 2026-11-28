"""FinnWoodlands (Tampere, Finland; 300 annotated forest images) as a test set in the unified classes.

Colours of annotations/<split>/semantic -> unified class: Ground, Track -> ground (1), Lake -> water (4), Obstacle ->
obstacle (7), Tree, Spruce, Birch, Pine -> tree (6), background -> 0 ignore (unlabelled; includes sky and tree crowns).
Forest floor is all "Ground" here, so scores are meaningful per navigation group, not for grass/mud/bush.
None of the models trained on this data: train and val together form data/segdata/lists/finnwoodlands_test.txt.

Run:  python3 -I scripts/prepare_finnwoodlands.py
"""
import glob
import os

import cv2
import numpy as np

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping/data"
SRC = os.path.join(ROOT, "finnwoodlands/extracted/FinnWoodlands")
OUT = os.path.join(ROOT, "segdata/finnwoodlands")
RGB_TO_CLASS = {(64, 0, 160): 1, (57, 240, 237): 1, (147, 228, 202): 4, (65, 20, 19): 7, (144, 96, 0): 6,
                (128, 10, 129): 6, (130, 44, 136): 6, (104, 173, 142): 6}

rows, counts, unknown = [], np.zeros(10, np.int64), 0
for split in ("train", "val"):
    os.makedirs(os.path.join(OUT, split), exist_ok=True)
    for p in sorted(glob.glob(f"{SRC}/annotations/{split}/semantic/*.png")):
        name = os.path.basename(p)
        bgr = cv2.imread(p)
        code = (bgr[..., 2].astype(np.int64) << 16) | (bgr[..., 1].astype(np.int64) << 8) | bgr[..., 0]
        lab = np.zeros(code.shape, np.uint8)
        for (r, g, b), c in RGB_TO_CLASS.items():
            lab[code == ((r << 16) | (g << 8) | b)] = c
        unknown += int(((lab == 0) & (code != 0)).sum())
        counts += np.bincount(lab.ravel(), minlength=10)
        out = os.path.join(OUT, split, name)
        cv2.imwrite(out, lab)
        rows.append(f"{SRC}/rgb/{split}/{name[:-4]}.jpg {out}")
open(os.path.join(ROOT, "segdata/lists/finnwoodlands_test.txt"), "w").write("\n".join(rows) + "\n")
print(len(rows), "images; unmapped pixels", unknown, "; share per class",
      {i: round(float(c / counts.sum()), 3) for i, c in enumerate(counts) if c})

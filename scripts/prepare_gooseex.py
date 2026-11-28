"""GOOSE-Ex (excavator ALICE and quadruped Spot, 2D) in the unified classes: data/segdata/lists/gooseex_train.txt and
gooseex_val.txt. Same class mapping as prepare_seg_data.py. Prints the water content per scenario.
Run:  cd scripts; python3 prepare_gooseex.py
"""
import collections
import os
import re
import zipfile

import cv2

from prepare_seg_data import GOOSE_BY_NAME, OUT, ROOT, lut_from, safe_extract

BASE = os.path.join(ROOT, "goose_ex")
LISTS = os.path.join(OUT, "lists")
STEM = re.compile(r"^(.+?_\d{19})_")

for split in ("train", "val"):
    rows, water = [], collections.Counter()
    seen = collections.Counter()
    with zipfile.ZipFile(os.path.join(BASE, "raw", f"gooseEx_2d_{split}.zip")) as z:
        members = z.namelist()
        csv = next(m for m in members if m.endswith("goose_label_mapping.csv"))
        names = {}
        for ln in z.read(csv).decode().splitlines()[1:]:
            name, key = ln.split(",")[:2]
            names[name] = int(key)
        lut = lut_from({names[n]: c for c, ns in GOOSE_BY_NAME.items() for n in ns if n in names})
        labels = {STEM.match(os.path.basename(m)).group(1): m for m in members if m.endswith("_labelids.png")}
        for m in sorted(x for x in members if "/images/" in x and x.endswith(".png")):
            match = STEM.match(os.path.basename(m))
            if not match or match.group(1) not in labels:
                continue
            scene = m.split("/")[3]
            img = safe_extract(z, m, os.path.join(BASE, "extracted"))
            out = os.path.join(OUT, "labels", f"gooseex_{split}", scene, match.group(1) + ".png")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if os.path.exists(out):
                lab = cv2.imread(out, cv2.IMREAD_UNCHANGED)
            else:
                raw = safe_extract(z, labels[match.group(1)], os.path.join(BASE, "extracted"))
                lab = lut[cv2.imread(raw, cv2.IMREAD_UNCHANGED)]
                cv2.imwrite(out, lab)
                os.remove(raw)
            rows.append(f"{img} {out}")
            seen[scene] += 1
            n = int((lab == 4).sum())
            water[scene] += n > 200
            water["__big"] += n > 0.02 * lab.size
            water["__pixels"] += n
            water["__labelled"] += int((lab > 0).sum())
    open(os.path.join(LISTS, f"gooseex_{split}.txt"), "w").write("\n".join(rows) + "\n")
    print(split, len(rows), "images; with water", sum(v for k, v in water.items() if not k.startswith("__")),
          "; water > 2% of image", water["__big"], f"; water share of labelled pixels {water['__pixels'] / max(water['__labelled'], 1):.3%}")
    print("  per scenario (with water / images):", {k: f"{water[k]}/{v}" for k, v in seen.items()})

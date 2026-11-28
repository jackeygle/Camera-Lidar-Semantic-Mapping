"""GOOSE train release as labelled training data in the unified classes: data/segdata/lists/goose_train.txt (all
scenes) and goose_winter.txt (scenes recorded October to March). Same class mapping as prepare_seg_data.py; only the
label images are read from the zip, the RGB images are extracted when missing. Also splits FinnWoodlands by scene:
frames 00000-00159 forest trail -> finnwoodlands_train.txt (rows repeated 8 times: 160 images next to thousands),
frames 00160-00299 lake shore -> finnwoodlands_shore.txt, the test set. The released val split is no use as a test:
50 consecutive frames of one trail with only ground and tree, labelled as coarse polygons that leave out all edges
(every model scores 0.99 on it).

Run:  cd scripts; python3 prepare_goose_train.py   (needs data/goose/raw/goose_2d_train.zip)
"""
import collections
import os
import zipfile

import cv2

from prepare_seg_data import GOOSE_BY_NAME, OUT, ROOT, lut_from, safe_extract

ZIP = os.path.join(ROOT, "goose/raw/goose_2d_train.zip")
EXT = os.path.join(ROOT, "goose/extracted")
LISTS = os.path.join(OUT, "lists")

rows, winter, scenes = [], [], collections.Counter()
with zipfile.ZipFile(ZIP) as z:
    members = z.namelist()
    csv = next(m for m in members if m.endswith("goose_label_mapping.csv"))
    names = {}
    for ln in z.read(csv).decode().splitlines()[1:]:
        name, key = ln.split(",")[:2]
        names[name] = int(key)
    lut = lut_from({names[n]: c for c, ns in GOOSE_BY_NAME.items() for n in ns})
    labels = {m.split("__")[-1].rsplit("_", 1)[0] + "|" + m.split("/")[2]: m for m in members
              if m.endswith("_labelids.png")}
    for m in sorted(x for x in members if x.endswith("_windshield_vis.png")):
        scene = m.split("/")[2]
        key = m.split("__")[-1].rsplit("_", 2)[0] + "|" + scene
        if key not in labels:
            continue
        img = safe_extract(z, m, EXT)
        out = os.path.join(OUT, "labels", "goose_train", scene, os.path.basename(labels[key]))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if not os.path.exists(out):
            raw = safe_extract(z, labels[key], EXT)
            cv2.imwrite(out, lut[cv2.imread(raw, cv2.IMREAD_UNCHANGED)])
            os.remove(raw)
        row = f"{img} {out}"
        rows.append(row)
        scenes[scene] += 1
        if int(scene[5:7]) in (10, 11, 12, 1, 2, 3):
            winter.append(row)
open(os.path.join(LISTS, "goose_train.txt"), "w").write("\n".join(rows) + "\n")
open(os.path.join(LISTS, "goose_winter.txt"), "w").write("\n".join(winter) + "\n")
print(len(rows), "labelled images,", len(winter), "October-March;", dict(scenes))

finn = [ln for ln in open(os.path.join(LISTS, "finnwoodlands_test.txt")) if ln.strip()]
frame = lambda ln: int(os.path.basename(ln.split()[0])[:-4])
forest = [ln for ln in finn if frame(ln) < 160]
shore = [ln for ln in finn if frame(ln) >= 160]
open(os.path.join(LISTS, "finnwoodlands_train.txt"), "w").write("".join(forest * 8))
open(os.path.join(LISTS, "finnwoodlands_shore.txt"), "w").write("".join(shore))
print("FinnWoodlands", len(forest), "forest train (x8),", len(shore), "shore test")

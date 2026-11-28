"""Stage 0 of the teacher/distillation plan: unify RELLIS-3D, RUGD and GOOSE 2D labels into 9 navigation classes.

Unified classes (uint8 PNG, 0 = ignore):
  1 ground (smooth/unvegetated)  2 grass  3 mud  4 water  5 bush  6 tree  7 static obstacle  8 dynamic  9 sky
To the earlier 4 navigation groups: ground = {1,2,3}, vegetation = {5,6}, water = {4}, obstacle = {7,8}, sky ignored.

Splits (one "image_path label_path" per line in data/segdata/lists/<dataset>_<split>.txt):
  rellis  official image train / val / test lists (contiguous blocks; val+test = the held-out frames)
  rugd    official scene split: train 12 scenes, val park-8 + trail-5, test creek, park-1, trail-7, trail-13
  goose   val release (962 labelled frames, 8 German scenes): test only, never used for training (the new site)

Run:  python3 -I scripts/prepare_seg_data.py
"""
import collections
import json
import os
import zipfile

import cv2
import numpy as np

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping/data"
OUT = os.path.join(ROOT, "segdata")
NAMES = ["ignore", "ground", "grass", "mud", "water", "bush", "tree", "obstacle", "dynamic", "sky"]

RELLIS = {1: 1, 3: 2, 4: 6, 5: 7, 6: 4, 7: 9, 8: 8, 9: 7, 10: 1, 12: 7, 15: 7, 17: 8, 18: 7, 19: 5, 23: 1, 27: 7,
          31: 4, 33: 3, 34: 7}
RUGD = {1: 1, 2: 1, 3: 2, 4: 6, 5: 7, 6: 4, 7: 9, 8: 8, 9: 7, 10: 1, 11: 1, 12: 7, 13: 1, 14: 1, 15: 7, 16: 8,
        17: 8, 18: 7, 19: 5, 20: 7, 21: 7, 23: 1, 24: 7}  # 0 void and 22 bridge ignored
GOOSE_BY_NAME = {
    1: ["cobble", "bikeway", "pedestrian_crossing", "road_marking", "sidewalk", "curb", "asphalt", "gravel", "soil",
        "snow", "leaves"],
    2: ["low_grass", "high_grass", "moss"],
    4: ["water"],
    5: ["bush", "hedge"],
    6: ["forest", "tree_crown", "tree_trunk", "tree_root", "scenery_vegetation"],
    7: ["traffic_cone", "obstacle", "street_light", "road_block", "boom_barrier", "debris", "building", "wall", "rock",
        "fence", "guard_rail", "pole", "traffic_sign", "misc_sign", "barrier_tape", "wire", "container", "barrel",
        "pipe", "traffic_light"],
    8: ["car", "bicycle", "person", "bus", "motorcycle", "rider", "animal", "truck", "on_rails", "caravan", "trailer",
        "kick_scooter", "heavy_machinery", "military_vehicle"],
    9: ["sky"],
}  # ignored: undefined, ego_vehicle, outlier, bridge, tunnel, rail_track, crops
RUGD_SPLIT = {"val": ["park-8", "trail-5"], "test": ["creek", "park-1", "trail-7", "trail-13"]}


def lut_from(mapping, size=256):
    lut = np.zeros(size, np.uint8)
    for k, v in mapping.items():
        lut[k] = v
    return lut


def safe_extract(zf, member, dest_root):
    dst = os.path.normpath(os.path.join(dest_root, member))
    if not dst.startswith(dest_root + os.sep):
        raise ValueError(f"unsafe path {member}")
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with zf.open(member) as s, open(dst, "wb") as d:
            while chunk := s.read(1 << 20):
                d.write(chunk)
    return dst


def write_label(path, make_label, stats):
    """Write the unified label (computed by make_label) unless it exists; add its pixel counts to stats."""
    if os.path.exists(path):
        lab = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    else:
        lab = make_label()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, lab)
    stats.update(dict(enumerate(np.bincount(lab.ravel(), minlength=len(NAMES)).tolist())))


def prepare_rellis(lists, stats):
    lut = lut_from(RELLIS)
    rellis = os.path.join(ROOT, "rellis")
    for split in ["train", "val", "test"]:
        rows = []
        for ln in open(os.path.join(rellis, "splits", f"{split}.lst")):
            if not ln.strip():
                continue
            img_rel, lab_rel = ln.split()
            out = os.path.join(OUT, "labels", "rellis", lab_rel)
            write_label(out, lambda: lut[cv2.imread(os.path.join(rellis, lab_rel), cv2.IMREAD_UNCHANGED)],
                        stats[f"rellis_{split}"])
            rows.append(f"{os.path.join(rellis, img_rel)} {out}")
        lists[f"rellis_{split}"] = rows


def prepare_rugd(lists, stats):
    raw = os.path.join(ROOT, "rugd", "raw")
    ext = os.path.join(ROOT, "rugd", "extracted")
    os.makedirs(ext, exist_ok=True)
    cmap = {}
    with zipfile.ZipFile(os.path.join(raw, "RUGD_annotations.zip")) as za:
        for m in za.namelist():
            if m.endswith("colormap.txt"):
                for ln in za.read(m).decode().splitlines():
                    i, _, r, g, b = ln.split()
                    cmap[(int(r), int(g), int(b))] = int(i)
        ann = {os.path.basename(m)[:-4]: m for m in za.namelist() if m.endswith(".png")}
        with zipfile.ZipFile(os.path.join(raw, "RUGD_frames-with-annotations.zip")) as zf:
            frames = {os.path.basename(m)[:-4]: m for m in zf.namelist() if m.endswith(".png")}
            # colour -> RUGD id -> unified id, via a 24-bit lookup
            lut24 = np.zeros(1 << 24, np.uint8)
            to_unified = lut_from(RUGD)
            for (r, g, b), i in cmap.items():
                lut24[(r << 16) | (g << 8) | b] = to_unified[i]
            for name in sorted(ann):
                if name not in frames:
                    continue
                scene = ann[name].split("/")[-2]
                split = next((s for s, scenes in RUGD_SPLIT.items() if scene in scenes), "train")
                img = safe_extract(zf, frames[name], ext)
                out = os.path.join(OUT, "labels", "rugd", scene, name + ".png")

                def make(member=ann[name]):
                    col = cv2.imread(safe_extract(za, member, ext))[:, :, ::-1].astype(np.uint32)
                    return lut24[(col[..., 0] << 16) | (col[..., 1] << 8) | col[..., 2]]

                write_label(out, make, stats[f"rugd_{split}"])
                lists.setdefault(f"rugd_{split}", []).append(f"{img} {out}")


def prepare_goose(lists, stats):
    raw = os.path.join(ROOT, "goose", "raw", "goose_2d_val.zip")
    ext = os.path.join(ROOT, "goose", "extracted")
    with zipfile.ZipFile(raw) as z:
        names = {}
        for ln in z.read("goose_label_mapping.csv").decode().splitlines()[1:]:
            name, key = ln.split(",")[:2]
            names[name] = int(key)
        mapping = {names[n]: c for c, ns in GOOSE_BY_NAME.items() for n in ns}
        lut = lut_from(mapping)
        members = z.namelist()
        labels = {m.split("__")[-1].rsplit("_", 1)[0] + "|" + m.split("/")[2]: m for m in members
                  if m.endswith("_labelids.png")}
        for m in sorted(x for x in members if x.endswith("_windshield_vis.png")):
            scene = m.split("/")[2]
            key = m.split("__")[-1].rsplit("_", 2)[0] + "|" + scene
            if key not in labels:
                continue
            img = safe_extract(z, m, ext)
            out = os.path.join(OUT, "labels", "goose", scene, os.path.basename(labels[key]))
            write_label(out, lambda: lut[cv2.imread(safe_extract(z, labels[key], ext), cv2.IMREAD_UNCHANGED)],
                        stats["goose_test"])
            lists.setdefault("goose_test", []).append(f"{img} {out}")


def main():
    lists, stats = {}, collections.defaultdict(collections.Counter)
    prepare_rellis(lists, stats)
    prepare_rugd(lists, stats)
    prepare_goose(lists, stats)
    os.makedirs(os.path.join(OUT, "lists"), exist_ok=True)
    summary = {}
    for key, rows in sorted(lists.items()):
        open(os.path.join(OUT, "lists", f"{key}.txt"), "w").write("\n".join(rows) + "\n")
        tot = sum(stats[key].values())
        share = {NAMES[i]: round(stats[key][i] / tot, 4) for i in range(len(NAMES))} if tot else {}
        summary[key] = {"images": len(rows), "pixel_share": share}
        print(f"{key:12s} {len(rows):6d} images  " + " ".join(f"{n}:{100 * v:.1f}" for n, v in share.items()))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

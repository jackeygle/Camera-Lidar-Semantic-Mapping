"""GOOSE train release as an unlabelled "new site" recording for target-domain distillation: extract only the RGB
(windshield_vis) images and list them with label "none". The GOOSE train labels are not extracted or used; the
GOOSE val release (different recording sessions) stays the test set.

Writes data/goose/extracted/images/train/... and data/segdata/lists/goose_unlab_train.txt.
Run:  python3 -I scripts/prepare_goose_unlabelled.py
"""
import os
import zipfile

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping/data"
ZIP = os.path.join(ROOT, "goose/raw/goose_2d_train.zip")
EXT = os.path.join(ROOT, "goose/extracted")

rows = []
with zipfile.ZipFile(ZIP) as z:
    for m in sorted(z.namelist()):
        if not m.endswith("_windshield_vis.png"):
            continue
        dst = os.path.normpath(os.path.join(EXT, m))
        if not dst.startswith(EXT + os.sep):
            raise ValueError(f"unsafe path {m}")
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(m) as s, open(dst, "wb") as d:
                while chunk := s.read(1 << 20):
                    d.write(chunk)
        rows.append(f"{dst} none")
open(os.path.join(ROOT, "segdata/lists/goose_unlab_train.txt"), "w").write("\n".join(rows) + "\n")
scenes = sorted({r.split("/images/train/")[1].split("/")[0] for r in rows})
print(f"{len(rows)} unlabelled GOOSE train images from {len(scenes)} scenes")
val = {ln.split()[0].split("/images/val/")[1].split("/")[0] for ln in open(os.path.join(ROOT, "segdata/lists/goose_test.txt"))}
print("scenes shared with the GOOSE val (test) release:", sorted(set(scenes) & val) or "none")

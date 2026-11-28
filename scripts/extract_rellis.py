"""Unzip data/raw/*/*.zip into one tree, data/rellis/, matching the RELLIS-3D README layout:

  data/rellis/<seq>/os1_cloud_node_kitti_bin/*.bin
  data/rellis/<seq>/os1_cloud_node_semantickitti_label_id/*.label
  data/rellis/<seq>/pylon_camera_node/*.jpg
  data/rellis/<seq>/pylon_camera_node_label_id/*.png
  data/rellis/<seq>/{poses.txt, calib.txt, camera_info.txt, transforms.yaml}
  data/rellis/splits/*.lst   data/rellis/ontology/   data/rellis/examples/

The zips disagree on the top folder name ("Rellis-3D/" vs "Rellis_3D/"); it is stripped.
Run:  python3 -I scripts/extract_rellis.py [name ...]   (default: every finished download)
"""
import os
import sys
import zipfile

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping/data"
RAW, OUT = os.path.join(ROOT, "raw"), os.path.join(ROOT, "rellis")
TOP = {"Rellis-3D", "Rellis_3D"}


def target(name, member):
    parts = [p for p in member.split("/") if p]
    if not parts:
        return None
    if name in ("ouster_split", "image_split"):
        return os.path.join("splits", *parts)
    if name == "ontology":
        return os.path.join("ontology", *parts[1:])
    if name.endswith("_example"):
        return os.path.join("examples", *parts)
    if parts[0] in TOP:
        parts = parts[1:]
    return os.path.join(*parts) if parts else None


def extract(name):
    d = os.path.join(RAW, name)
    if not os.path.exists(os.path.join(d, ".done")):
        print(f"[skip] {name}: download not finished")
        return
    stamp = os.path.join(d, ".extracted")
    if os.path.exists(stamp):
        print(f"[skip] {name}: already extracted")
        return
    zips = [f for f in os.listdir(d) if f.endswith(".zip")]
    n = 0
    for z in zips:
        with zipfile.ZipFile(os.path.join(d, z)) as zf:
            for info in zf.infolist():
                rel = target(name, info.filename)
                if rel is None or info.is_dir():
                    continue
                dst = os.path.normpath(os.path.join(OUT, rel))
                if not dst.startswith(OUT + os.sep):  # refuse paths escaping OUT
                    raise ValueError(f"unsafe path in {z}: {info.filename}")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with zf.open(info) as src, open(dst, "wb") as f:
                    while chunk := src.read(1 << 20):
                        f.write(chunk)
                n += 1
    open(stamp, "w").write(f"{n}\n")
    print(f"[ok  ] {name}: {n} files")


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(os.listdir(RAW))
    for nm in names:
        extract(nm)

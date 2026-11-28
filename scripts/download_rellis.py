"""Download the RELLIS-3D files we need (KITTI-format LiDAR + images + labels + calib).

Run:  source /etc/profile; module load scicomp-pytorch-env/2026.1
      python3 -I scripts/download_rellis.py [--only small]
Google Drive IDs are copied from third_party/RELLIS-3D/README.md.
"""
import argparse
import os
import sys
import time

import gdown

OUT = "/scratch/work/zhangx29/rellis_semantic_mapping/data/raw"

# (name, google drive id, approx size) — small files first so they finish fast
FILES = [
    ("ontology", "1K8Zf0ju_xI5lnx3NTDLJpVTs59wmGPI6", "18KB"),
    ("camera_intrinsic", "1NAigZTJYocRSOTfgFBddZYnDsI_CSpwK", "2KB"),
    ("camera2ouster_extrinsic", "19EOqWS9fDUFp4nsBrMCa69xs9LgIlS2e", "3KB"),
    ("ouster_split", "1raQJPySyqDaHpc53KPnJVl3Bln6HlcVS", "75KB"),
    ("image_split", "1zHmnVaItcYJAWat3Yti1W_5Nfux194WQ", "44KB"),
    ("ouster_example", "1QikPnpmxneyCuwefr6m50fBOSB2ny4LC", "24MB"),
    ("image_example", "1wIig-LCie571DnK72p2zNAYYWeclEz1D", "3MB"),
    ("ouster_poses", "1V3PT_NJhA41N7TBLp5AbW31d0ztQDQOX", "174MB"),
    ("ouster_labels", "12bsblHXtob60KrjV7lGXUQTdC5PhV8Er", "174MB"),
    ("image_labels_id", "16URBUQn_VOGvUqfms-0I8HHKMtjPHsu5", "94MB"),
    ("ouster_bin", "1lDSVRf_kZrD0zHHMsKJ0V1GN9QATR4wH", "14GB"),
    ("images", "1F3Leu0H_m6aPVpZITragfreO_SGtL2yV", "11GB"),
]
SMALL = {"ontology", "camera_intrinsic", "camera2ouster_extrinsic", "ouster_split",
         "image_split", "ouster_example", "image_example"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["small", "all"], default="all")
    args = ap.parse_args()

    failed = []
    for name, fid, size in FILES:
        if args.only == "small" and name not in SMALL:
            continue
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(d, ".done")):
            print(f"[skip] {name} already done", flush=True)
            continue
        print(f"[get ] {name} ({size})", flush=True)
        t0 = time.time()
        # output ending in "/" keeps the original Drive filename
        path = None
        for attempt in range(3):
            try:
                path = gdown.download(id=fid, output=d + "/", quiet=False, resume=True)
            except Exception as e:  # Drive quota / network hiccups
                print(f"[warn] {name} attempt {attempt + 1}: {e}", flush=True)
                path = None
            if path:
                break
            time.sleep(30)
        if path:
            open(os.path.join(d, ".done"), "w").write(os.path.basename(path) + "\n")
            print(f"[ok  ] {name} -> {path} ({time.time() - t0:.0f}s)", flush=True)
        else:
            failed.append(name)
            print(f"[FAIL] {name}", flush=True)

    print("FAILED: " + ", ".join(failed) if failed else "ALL DONE", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

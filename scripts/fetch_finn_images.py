"""Download the unlabelled FinnWoodlands left camera images, one Drive file at a time, resumable.

Reads data/finnwoodlands/full_file_list.json ([id, path] pairs). Writes data/finnwoodlands/full/<seq>/images_left/.
Keeps a file only if it starts with the JPEG marker; stops after 20 failures in a row (Drive rate limit).
Run with the system Python, without env.sh:  /usr/bin/python3 scripts/fetch_finn_images.py [limit]
"""
import json
import os
import sys
import time
import urllib.request

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping/data/finnwoodlands"
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9
rows = [(i, p) for i, p in json.load(open(os.path.join(ROOT, "full_file_list.json")))
        if "/images_left/" in p and p.endswith(".jpg") and ".." not in p]
done = fails = 0
t0 = time.time()
for fid, rel in rows:
    out = os.path.join(ROOT, "full", rel)
    if os.path.exists(out):
        continue
    if done >= limit:
        break
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        req = urllib.request.Request(f"https://drive.google.com/uc?export=download&id={fid}",
                                     headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=60).read()
        if data[:2] != b"\xff\xd8":
            raise ValueError(f"not a JPEG: {data[:40]!r}")
        with open(out + ".part", "wb") as f:
            f.write(data)
        os.rename(out + ".part", out)
        done, fails = done + 1, 0
    except Exception as e:
        fails += 1
        print("fail", rel, str(e)[:100], flush=True)
        time.sleep(5 * fails)
        if fails >= 20:
            print("stopping: 20 failures in a row", flush=True)
            break
    if done and done % 200 == 0:
        print(f"{done} images, {done / (time.time() - t0):.1f}/s", flush=True)
print(f"{len(rows)} listed, {done} new this run", flush=True)

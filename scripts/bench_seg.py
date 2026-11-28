"""Inference speed of every segmentation model on one GPU, at the evaluation resolution (1152 x 720, the RELLIS
image with short side 720), batch 1, bf16 (fp16 without bf16 support), after warm-up.

Run (GPU):  python3 scripts/bench_seg.py [--json out]
"""
import argparse
import json
import os
import time

import torch

import seg_models
from eval_seg import OriginalHRNet

R = "/scratch/work/zhangx29/rellis_semantic_mapping/runs"
MODELS = [("hrnet_rellis", None), ("hrnet", "T1p_hrnet_RR"), ("dinov2", "T3_dino_RR"), ("mask2former", "T2_m2f_RR"),
          ("segformer", "T5_segf_RR"), ("segformer_b0", "S_b0_kd"), ("segformer_b1", "S_b1_kd"),
          ("segformer_b2", "S_b2_kd"),
          ("ensemble", "dinov2:T3_dino_RR,mask2former:T2_m2f_RR")]

ap = argparse.ArgumentParser()
ap.add_argument("--json")
ap.add_argument("--iters", type=int, default=100)
a = ap.parse_args()
dev = torch.device("cuda")
amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
x = torch.randn(1, 3, 720, 1152, device=dev)
out = {"gpu": torch.cuda.get_device_name(), "input": [720, 1152], "results": {}}
print(out["gpu"])
for kind, run in MODELS:
    if kind == "hrnet_rellis":
        m = OriginalHRNet()
    elif kind == "ensemble":
        m = seg_models.Ensemble([(k, f"{R}/{r}/final.pt") for k, r in (p.split(":") for p in run.split(","))])
    else:
        if not os.path.exists(f"{R}/{run}/final.pt"):
            print("missing", run)
            continue
        m = seg_models.build(kind)
        s = torch.load(f"{R}/{run}/final.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(s.get("model", s))
    m = m.to(dev).eval()
    params = sum(p.numel() for p in m.parameters()) / 1e6
    with torch.no_grad(), torch.autocast("cuda", dtype=amp):
        for _ in range(10):
            m.logits(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(a.iters):
            m.logits(x)
        torch.cuda.synchronize()
    ms = 1000 * (time.time() - t0) / a.iters
    name = run or kind
    out["results"][name] = {"kind": kind, "params_M": params, "ms": ms}
    print(f"{name:40s} {params:7.1f} M params  {ms:7.1f} ms/image")
    del m
    torch.cuda.empty_cache()
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)

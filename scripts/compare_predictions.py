"""Pairwise comparison of two semantic maps against GT, split by voxel set:
  both      voxels labelled by A and by B (same voxels -> directly comparable accuracy)
  only A    voxels only A labels (e.g. voxels a visibility test rejected in B: how often were they wrong in A?)
  only B    voxels only B labels

Run:  python3 -I scripts/compare_predictions.py <seq> <prefix A> <prefix B> [--json out]
"""
import argparse
import json

import numpy as np

import rellis as R
from evaluate_semantic import CLASS_IDS, gt_voxels, load_pred

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--res", type=float, default=0.2)
ap.add_argument("--json")
args = ap.parse_args()

gk, gc = gt_voxels(args.seq, args.res)
grp = R.GROUP_OF[CLASS_IDS].astype(np.int64)


def with_gt(prefix):
    k, c, _, _ = load_pred(prefix, args.res)
    common, gi, pi = np.intersect1d(gk, k, assume_unique=True, return_indices=True)
    return common, c[pi], gc[gi]


ka, ca, ga = with_gt(args.a)
kb, cb, gb = with_gt(args.b)
both, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
only_a = np.setdiff1d(np.arange(len(ka)), ia)
only_b = np.setdiff1d(np.arange(len(kb)), ib)


def acc(pred, gt):
    if len(pred) == 0:
        return None, None
    return float((pred == gt).mean()), float((grp[pred] == grp[gt]).mean())


out = {"both": {"n": int(len(both)), "A": acc(ca[ia], ga[ia]), "B": acc(cb[ib], gb[ib])},
       "only_A": {"n": int(len(only_a)), "A": acc(ca[only_a], ga[only_a])},
       "only_B": {"n": int(len(only_b)), "B": acc(cb[only_b], gb[only_b])}}
fmt = lambda t: "-" if t[0] is None else f"acc {t[0]:.3f} / group-acc {t[1]:.3f}"  # noqa: E731
print(f"A = {args.a.split('/')[-1]}, B = {args.b.split('/')[-1]}")
print(f"  both   {out['both']['n']:8d}   A {fmt(out['both']['A'])}   B {fmt(out['both']['B'])}")
print(f"  only A {out['only_A']['n']:8d}   A {fmt(out['only_A']['A'])}")
print(f"  only B {out['only_B']['n']:8d}   B {fmt(out['only_B']['B'])}")
if args.json:
    json.dump(out, open(args.json, "w"), indent=1)

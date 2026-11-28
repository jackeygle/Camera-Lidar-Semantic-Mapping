"""Aggregate the final semantic runs over the test sequences (00000, 00002, 00003, 00004; 00001 was used for tuning).

Scores are pooled over all voxels of all test sequences (one confusion matrix), not averaged per sequence.
Writes to outputs/full/summary/:
  semantic_table.md      main table: labelled voxels, accuracy and mIoU (18 classes and 4 navigation groups)
  per_class_iou.md       per-class IoU of the selected methods
  coverage_curves.png    accuracy vs number of labelled voxels when keeping voxels with >= k observations
  gain_at_equal_coverage.md  accuracy gain over the "points, no visibility test, count fusion" curve at the same
                         number of labelled voxels (baseline accuracy interpolated in log(voxels)), per sequence
  results.json           everything above as numbers

Run:  python3 -I scripts/summarise_results.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import rellis as R
from evaluate_semantic import CLASS_IDS, NC, gt_voxels, load_pred

ROOT = "/scratch/work/zhangx29/rellis_semantic_mapping/outputs/full"
OUT = os.path.join(ROOT, "summary")
TESTS = ["00000", "00002", "00003", "00004"]
METHODS = [  # (run name, label in tables, family)
    ("pt_last", "Points, no visibility test, last label only", "single-frame"),
    ("pt_none", "Points, no visibility test, count fusion", "points"),
    ("pt_zb_c16", "Points + z-buffer (16 px)", "points"),
    ("pt_zb_c32", "Points + z-buffer (32 px)", "points"),
    ("pt_rc_r0.1", "Points + map ray casting (margin 0.6 m + 10%)", "points"),
    ("pt_rc_r0.0", "Points + map ray casting (margin 0.6 m)", "points"),
    ("px_none", "Pixel rays, all occupied voxels (no occlusion)", "pixels"),
    ("px_rc", "Pixel rays, first occupied voxel", "pixels"),
    ("px_rcd", "Pixel rays, depth-constrained first voxel", "pixels"),
]
# Step 8: HRNet labels instead of the human ones (hrsub: only the human-labelled frames; hr: every frame)
HR_METHODS = [
    ("pt_none", "Human labels, points, no visibility test", "points"),
    ("hrsub_pt_none", "HRNet on the same frames, points, no visibility test", "points"),
    ("hr_pt_none", "HRNet on all frames, points, no visibility test", "points"),
    ("pt_zb_c32", "Human labels, points + z-buffer (32 px)", "points"),
    ("hrsub_pt_zb_c32", "HRNet on the same frames, points + z-buffer (32 px)", "points"),
    ("hr_pt_zb_c32", "HRNet on all frames, points + z-buffer (32 px)", "points"),
    ("px_none", "Human labels, pixel rays (no occlusion)", "pixels"),
    ("hr_px_none", "HRNet on all frames, pixel rays (no occlusion)", "pixels"),
    ("px_rcd", "Human labels, pixel rays depth-constrained", "pixels"),
    ("hr_px_rcd", "HRNet on all frames, pixel rays depth-constrained", "pixels"),
]
KS = [1, 2, 3, 4, 6, 8]
GROUP = R.GROUP_OF[CLASS_IDS].astype(np.int64) - 1  # compact class -> group 0..3


def confusion(gt, pred, n):
    return np.bincount(gt * n + pred, minlength=n * n).reshape(n, n)


def metrics(cm):
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1) - tp
    present = cm.sum(1) > 0
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    return {"acc": float(tp.sum() / max(cm.sum(), 1)), "miou": float(np.nanmean(iou[present])),
            "iou": [None if np.isnan(x) else float(x) for x in iou], "support": cm.sum(1).tolist()}


def main():
    os.makedirs(OUT, exist_ok=True)
    gts = {s: gt_voxels(s, 0.2) for s in TESTS}
    gt_total = sum(len(gts[s][0]) for s in TESTS)
    res = {}
    seen = set()
    for name, label, fam in METHODS + HR_METHODS:
        if name in seen:
            continue
        seen.add(name)
        per_k, per_seq = {}, {s: {} for s in TESTS}
        for k in KS:
            cm_f = np.zeros((NC, NC), np.int64)
            cm_g = np.zeros((4, 4), np.int64)
            n_lab = 0
            for s in TESTS:
                path = os.path.join(ROOT, "semantic", s, name)
                if not os.path.exists(path + "_semantic.bin"):
                    raise FileNotFoundError(path)
                pk, pc, nobs, _ = load_pred(path, 0.2)
                keep = nobs >= k
                pk, pc = pk[keep], pc[keep]
                gk, gc = gts[s]
                _, gi, pi = np.intersect1d(gk, pk, assume_unique=True, return_indices=True)
                cf = confusion(gc[gi], pc[pi], NC)
                cm_f += cf
                cm_g += confusion(GROUP[gc[gi]], GROUP[pc[pi]], 4)
                n_lab += len(gi)
                per_seq[s][k] = {"voxels": int(len(gi)), "acc": float(np.trace(cf) / max(cf.sum(), 1))}
            per_k[k] = {"voxels": int(n_lab), "coverage": n_lab / gt_total, "fine": metrics(cm_f),
                        "group": metrics(cm_g)}
        res[name] = {"label": label, "family": fam, "k": per_k, "per_seq": per_seq}
        print(f"{name:12s} k=1 voxels {per_k[1]['voxels']:8d} acc {per_k[1]['fine']['acc']:.3f} "
              f"mIoU {per_k[1]['fine']['miou']:.3f} g-acc {per_k[1]['group']['acc']:.3f} "
              f"g-mIoU {per_k[1]['group']['miou']:.3f}")

    with open(os.path.join(OUT, "semantic_table.md"), "w") as f:
        f.write(f"Test sequences {', '.join(TESTS)} pooled; GT voxels {gt_total}. k = 1 (every labelled voxel).\n\n")
        f.write("| Method | Labelled voxels | Coverage | Acc (18 cl.) | mIoU (18 cl.) | Acc (4 groups) | mIoU (4 groups) |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for name, label, _ in METHODS:
            r = res[name]["k"][1]
            f.write(f"| {label} | {r['voxels']:,} | {100 * r['coverage']:.1f}% | {r['fine']['acc']:.3f} | "
                    f"{r['fine']['miou']:.3f} | {r['group']['acc']:.3f} | {r['group']['miou']:.3f} |\n")
        f.write("\nSame methods keeping only voxels with >= k label observations (acc 18 classes / labelled voxels):\n\n")
        f.write("| Method | " + " | ".join(f"k={k}" for k in KS) + " |\n|---|" + "---:|" * len(KS) + "\n")
        for name, label, _ in METHODS:
            cells = [f"{res[name]['k'][k]['fine']['acc']:.3f} / {res[name]['k'][k]['voxels'] / 1e3:.0f}k"
                     if res[name]["k"][k]["voxels"] else "-" for k in KS]
            f.write(f"| {label} | " + " | ".join(cells) + " |\n")

    with open(os.path.join(OUT, "hrnet_table.md"), "w") as f:
        f.write("Step 8, test sequences pooled. k = 1 and k = 3 (voxels with >= 3 label observations).\n\n")
        f.write("| Method | Voxels (k=1) | Acc (k=1) | mIoU (k=1) | Acc 4 groups (k=1) | Voxels (k=3) | Acc (k=3) |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for name, label, _ in HR_METHODS:
            r1, r3 = res[name]["k"][1], res[name]["k"][3]
            f.write(f"| {label} | {r1['voxels']:,} | {r1['fine']['acc']:.3f} | {r1['fine']['miou']:.3f} | "
                    f"{r1['group']['acc']:.3f} | {r3['voxels']:,} | {r3['fine']['acc']:.3f} |\n")

    with open(os.path.join(OUT, "per_class_iou.md"), "w") as f:
        sel = ["pt_last", "pt_none", "pt_zb_c32", "px_none", "px_rcd", "hr_pt_none"]
        f.write("| Class | GT voxels | " + " | ".join(sel) + " |\n|---|---:|" + "---:|" * len(sel) + "\n")
        sup = res["pt_none"]["k"][1]["fine"]["support"]
        for ci, cid in enumerate(CLASS_IDS):
            if sup[ci] == 0:
                continue
            vals = [res[n]["k"][1]["fine"]["iou"][ci] for n in sel]
            f.write(f"| {R.NAMES[int(cid)]} | {sup[ci]:,} | " +
                    " | ".join("-" if v is None else f"{v:.3f}" for v in vals) + " |\n")

    def baseline_acc(seq, voxels):
        """Accuracy of the pt_none curve at the given voxel count (nan outside its range)."""
        pts = sorted((res["pt_none"]["per_seq"][seq][k]["voxels"], res["pt_none"]["per_seq"][seq][k]["acc"])
                     for k in KS)
        xs = np.log([p[0] for p in pts])
        ys = [p[1] for p in pts]
        x = np.log(max(voxels, 1))
        return float(np.interp(x, xs, ys)) if xs[0] <= x <= xs[-1] else float("nan")

    with open(os.path.join(OUT, "gain_at_equal_coverage.md"), "w") as f:
        f.write("Accuracy (18 classes) minus the accuracy of 'points, no visibility test, count fusion' at the same "
                "number of labelled voxels, in percentage points; '-' = outside the baseline's coverage range.\n\n")
        f.write("| Method | k | " + " | ".join(TESTS) + " |\n|---|---:|" + "---:|" * len(TESTS) + "\n")
        for name, label, _ in METHODS:
            if name == "pt_none":
                continue
            for k in (1, 2, 4):
                vals = []
                for s in TESTS:
                    r = res[name]["per_seq"][s].get(k)
                    if not r or r["voxels"] == 0:
                        vals.append("-")
                        continue
                    g = r["acc"] - baseline_acc(s, r["voxels"])
                    vals.append("-" if np.isnan(g) else f"{100 * g:+.1f}")
                    res[name].setdefault("gain", {}).setdefault(s, {})[k] = None if np.isnan(g) else g
                f.write(f"| {label} | {k} | " + " | ".join(vals) + " |\n")

    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    style = {"single-frame": ":", "points": "-", "pixels": "--"}
    for name, label, fam in METHODS:
        ks = [k for k in KS if res[name]["k"][k]["voxels"] > 0]
        xs = [res[name]["k"][k]["voxels"] / 1e3 for k in ks]
        for ax, key in zip(axs, ["fine", "group"]):
            ys = [res[name]["k"][k][key]["acc"] for k in ks]
            ax.plot(xs, ys, style[fam], marker="s" if len(ks) == 1 else "o", ms=5 if len(ks) == 1 else 4,
                    label=label)
    for ax, title in zip(axs, ["18 classes", "4 navigation groups"]):
        ax.set_xlabel("labelled voxels matched to GT [thousands]  (each curve: k = 1 right ... 8 left)")
        ax.set_ylabel("voxel accuracy")
        ax.set_title(f"Accuracy vs coverage, {title}")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7.5, loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "coverage_curves.png"), dpi=110)
    json.dump({"tests": TESTS, "gt_voxels": gt_total, "classes": CLASS_IDS.tolist(), "results": res},
              open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

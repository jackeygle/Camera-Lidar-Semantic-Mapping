"""Step 3: segmentation models in the 3D map, held-out frames pooled (00001 all, 00000 1706-2846, 00002 2158-4146).

4 navigation groups only: 9-class models write one representative RELLIS id per class, so fine classes are meaningless.
Per model: camera-only map (points + z-buffer 32 px), and with SalsaNext labels stored separately (camera priority).
Camera region = voxels that model's camera-only map labels. Also per-group IoU.

Writes outputs/full/summary/students_3d.md.
Run:  python3 -I scripts/summarise_students.py
"""
import numpy as np

import summarise_fusion as SF
from evaluate_semantic import gt_voxels, load_pred

MODELS = [("Human labels (reference)", "ho:human_zb32", "o:o_zb32_lidsep"),
          ("HRNet, RELLIS only", "ho:hr_zb32", "o:o_hr_zb32_lidsep"),
          ("SegFormer-B1 student", "o:st_s_b1_kd_zb32", "o:st_s_b1_kd_sep"),
          ("SegFormer-B2 student", "o:st_s_b2_gt_zb32", "o:st_s_b2_gt_sep"),
          ("SegFormer-B2 winter (S_b2_wf)", "o:st_s_b2_wf_zb32", "o:st_s_b2_wf_sep"),
          ("DINOv2 teacher", "o:st_t_dino_zb32", "o:st_t_dino_sep")]


def score(run, gt, cam_keys=None):
    cm = np.zeros((4, 4), np.int64)
    ok_c = n_c = 0
    for s, ho, o in SF.SEGS:
        gk, gc = gt[s]
        pk, pc, _, _ = load_pred(SF.path(s, ho, o, run), 0.2)
        _, gi, pi = np.intersect1d(gk, pk, assume_unique=True, return_indices=True)
        t, q = SF.GROUP[gc[gi]], SF.GROUP[pc[pi]]
        cm += np.bincount(t * 4 + q, minlength=16).reshape(4, 4)
        if cam_keys is not None:
            inc = np.isin(pk[pi], cam_keys[s])
            ok_c, n_c = ok_c + (t == q)[inc].sum(), n_c + inc.sum()
    tp = np.diag(cm).astype(float)
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    return {"n": int(cm.sum()), "acc": tp.sum() / cm.sum(), "miou": iou.mean(), "iou": iou,
            "cam": ok_c / n_c if n_c else None}


def main():
    gt = {s: gt_voxels(s, 0.2) for s, _, _ in SF.SEGS}
    lines = ["# Segmentation models in the 3D map\n\nHeld-out frames pooled, 4 navigation groups, k = 1.\n\n"
             "| Camera labels | Map | Voxels | Acc | mIoU | ground | vegetation | water | obstacle | Acc in camera region |\n"
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"]
    for label, cam, sep in MODELS:
        keys = {s: load_pred(SF.path(s, ho, o, cam), 0.2)[0] for s, ho, o in SF.SEGS}
        for name, run, k in [("camera", cam, None), ("camera + lidar", sep, keys)]:
            r = score(run, gt, k)
            region = f"{r['cam']:.3f}" if r["cam"] is not None else "–"
            lines.append(f"| {label} | {name} | {r['n']:,} | {r['acc']:.3f} | {r['miou']:.3f} | " +
                         " | ".join(f"{v:.3f}" for v in r["iou"]) + f" | {region} |\n")
    out = "/scratch/work/zhangx29/rellis_semantic_mapping/outputs/full/summary/students_3d.md"
    open(out, "w").write("".join(lines))
    print("".join(lines))


if __name__ == "__main__":
    main()

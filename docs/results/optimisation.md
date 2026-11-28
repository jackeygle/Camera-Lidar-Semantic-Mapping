# Optimisation round (2026-10-25)

Evaluation note: the RELLIS splits are contiguous blocks per sequence. Sequence 00001 is entirely val/test and
00003/00004 entirely train for both released networks (HRNet+OCR images, SalsaNext point clouds). Honest numbers
for anything using network labels come from the held-out frames: 00001 all, 00000 frames 1706-2846, 00002 frames
2158-4146 (`jobs/heldout.txt`).

## A. Lidar semantic labels (SalsaNext, 360°, every scan)

SalsaNext point accuracy / mIoU (18 classes): train frames 0.916 / 0.724, test frames 0.824 / 0.401 (paper: 0.402).

Held-out frames, pooled, k = 1:

| Labels | Voxels | Acc | Acc 4 groups | mIoU 4 groups | Acc in camera region |
|---|---:|---:|---:|---:|---:|
| Human camera + z-buffer 32 px | 338,438 | 0.842 | 0.899 | 0.542 | 0.842 |
| SalsaNext only | 4,167,485 | 0.823 | 0.865 | 0.579 | – |
| Human camera + z-buffer + lidar (all points, confidence) | 4,167,485 | 0.825 | 0.866 | 0.582 | 0.857 |
| Human camera + z-buffer + lidar, camera priority (w 0.25, weighted votes) | 4,167,485 | 0.825 | 0.867 | – | 0.860 |
| HRNet + z-buffer + lidar (no human labels) | 4,167,485 | 0.824 | 0.866 | 0.583 | 0.854 |

12x the labelled voxels for about 2 points of accuracy. Inside the camera region the fusion helps on the pooled
held-out frames (+1.8) but hurts on 00001 alone (0.838 -> 0.814 with camera priority), where SalsaNext is weak.
Strict camera priority would need separate camera/lidar counts per voxel (not implemented).

## B. Observation weights

Edge down-weighting (5 px, 0.3), range decay (20 m), weighted votes: all within ±0.3 points on 00001 and the test
sequences. No measurable benefit; per-frame majority voting already absorbs single-pixel weights.

## C. Traversability (scripts/traversability.py)

Rules for a Warthog-sized vehicle (height 1.5 m: lidar 1.4 m above the mapped ground; clearance 0.3 m; slope 20°;
step 0.3 m). Moving classes (person, vehicle) are removed before the geometry (`analyse_geometry.py --dynamic`).
Driven footprint = cells within 0.7 m of the trajectory, known traversable.

| Footprint marked lethal | 00000 | 00001 (unseen by both networks) |
|---|---:|---:|
| Geometry only | 33.8% | 35.8% |
| Camera semantics | 31.4% | 34.3% |
| Camera + lidar semantics | **4.8%** | **5.0%** |

91% of the false obstacles on the footprint were GT "person" voxels: a person walking ahead of the vehicle leaves a
trail that free-space rays clear only slowly. Camera labels rarely reach these voxels (often within 2 m, half the
frames unlabelled); 360° lidar labels do.

Lethal agreement with the reference map (same geometry and rules, GT classes), 00001: geometry only 0.931
(precision 0.553), camera + lidar 0.993 (precision 0.963).

## Teacher candidates (zero-shot, ADE20K models mapped to 4 groups, 233 images of 00001)

| Model | Params | ms/image (V100, short side 720) | Acc | mIoU | ground | vegetation | water | obstacle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HRNet+OCR (RELLIS-trained) | – | – | 0.943 | 0.784 | 0.912 | 0.876 | 0.607 | 0.743 |
| Mask2Former Swin-L | 215 M | 162 | 0.730 | 0.502 | 0.695 | 0.292 | 0.481 | 0.541 |
| OneFormer Swin-L | 219 M | 192 | 0.755 | 0.525 | 0.716 | 0.360 | 0.442 | 0.581 |
| SegFormer-B5 | 85 M | 127 | 0.763 | 0.503 | 0.722 | 0.395 | 0.489 | 0.405 |

Zero-shot general models are far behind on vegetation (RELLIS "bush" vs ADE "grass/field" definitions): a teacher
must be fine-tuned on off-road data first.

# Segmentation models in the 3D map

Held-out frames pooled, 4 navigation groups, k = 1.

| Camera labels | Map | Voxels | Acc | mIoU | ground | vegetation | water | obstacle | Acc in camera region |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Human labels (reference) | camera | 338,438 | 0.899 | 0.542 | 0.833 | 0.827 | 0.229 | 0.277 | – |
| Human labels (reference) | camera + lidar | 4,167,485 | 0.867 | 0.589 | 0.590 | 0.836 | 0.132 | 0.799 | 0.899 |
| HRNet, RELLIS only | camera | 408,534 | 0.884 | 0.538 | 0.800 | 0.807 | 0.207 | 0.338 | – |
| HRNet, RELLIS only | camera + lidar | 4,167,485 | 0.866 | 0.588 | 0.587 | 0.836 | 0.129 | 0.800 | 0.884 |
| SegFormer-B1 student | camera | 409,251 | 0.888 | 0.545 | 0.806 | 0.815 | 0.222 | 0.337 | – |
| SegFormer-B1 student | camera + lidar | 4,167,485 | 0.867 | 0.591 | 0.588 | 0.836 | 0.139 | 0.800 | 0.888 |
| SegFormer-B2 student | camera | 409,204 | 0.887 | 0.539 | 0.804 | 0.813 | 0.204 | 0.334 | – |
| SegFormer-B2 student | camera + lidar | 4,167,485 | 0.867 | 0.589 | 0.588 | 0.836 | 0.134 | 0.800 | 0.887 |
| SegFormer-B2 winter (S_b2_wf) | camera | 409,166 | 0.885 | 0.544 | 0.804 | 0.806 | 0.229 | 0.338 | – |
| SegFormer-B2 winter (S_b2_wf) | camera + lidar | 4,167,485 | 0.866 | 0.592 | 0.588 | 0.836 | 0.142 | 0.800 | 0.885 |
| DINOv2 teacher | camera | 408,675 | 0.888 | 0.544 | 0.808 | 0.813 | 0.223 | 0.332 | – |
| DINOv2 teacher | camera + lidar | 4,167,485 | 0.867 | 0.591 | 0.588 | 0.836 | 0.139 | 0.800 | 0.888 |

## Winter models (2026-11-02)

Trained on RELLIS + RUGD + GOOSE train (S_b2_w), plus the 160 FinnWoodlands forest-trail frames x8 (S_b2_wf). Test: the 140
lake-shore frames of FinnWoodlands, which no model trained on (`jobs/eval_winter.sbatch`). The released val split is no
test: 50 consecutive frames, two classes, coarse labels; every model scores 0.99 on it.

| Model | Shore acc (4 groups) | ground | vegetation | obstacle | RELLIS test acc | RELLIS water IoU |
|---|---:|---:|---:|---:|---:|---:|
| S_b2_gt | 0.685 | 0.677 | 0.579 | 0.093 | 0.951 | 0.711 |
| S_b2_w | 0.800 | 0.794 | 0.719 | 0.135 | 0.939 | 0.697 |
| S_b2_wf | 0.795 | 0.779 | 0.724 | 0.223 | 0.935 | 0.661 |

GOOSE test gains are not counted: its scenes are also in GOOSE train. Lake is frozen there: water IoU says nothing.

Held-out RELLIS in the map (camera labels, min_water_cells 10): S_b2_wf finds 7/9 puddles with 2/8 false regions, S_b2_gt
7/9 with 3/10, 20 regions in all, so no difference to read into; camera-region accuracy 0.885 against 0.887; driven-path
lethal share unchanged. S_b2_wf is the default model.

### Selection sequence 00001 (unseen by both networks)

| Method | Labelled voxels | Acc (18 cl.) | mIoU (18 cl.) | Acc (4 groups) | mIoU (4 groups) |
|---|---:|---:|---:|---:|---:|
| Anchor: points + z-buffer 32 px (human camera labels) | 149,520 | 0.838 | 0.450 | 0.881 | 0.523 |
| SalsaNext lidar labels only (no camera) | 1,514,541 | 0.673 | 0.373 | 0.725 | 0.465 |
| Anchor + lidar labels (all points) | 1,514,541 | 0.673 | 0.374 | 0.725 | 0.466 |
| Anchor + lidar labels outside the image | 1,505,078 | 0.673 | 0.376 | 0.724 | 0.466 |
| Anchor + lidar labels, weight 0.5 | 1,514,541 | 0.674 | 0.375 | 0.725 | 0.467 |
| Anchor + lidar labels weighted by confidence | 1,514,541 | 0.676 | 0.375 | 0.727 | 0.468 |
| Anchor + edge down-weighting (5 px, 0.3) | 149,520 | 0.839 | 0.452 | 0.881 | 0.524 |
| Anchor + range decay (20 m) | 149,520 | 0.838 | 0.450 | 0.881 | 0.523 |
| Anchor + weighted votes | 149,520 | 0.839 | 0.452 | 0.882 | 0.524 |
| Anchor + edge down-weighting + weighted votes | 149,520 | 0.841 | 0.454 | 0.883 | 0.527 |
| Anchor + lidar (confidence) + edge + weighted votes | 1,514,541 | 0.676 | 0.376 | 0.728 | 0.469 |

### Test sequences 00000/00002/00003/00004 pooled (networks saw most of these frames)

| Method | Labelled voxels | Acc (18 cl.) | mIoU (18 cl.) | Acc (4 groups) | mIoU (4 groups) |
|---|---:|---:|---:|---:|---:|
| Anchor: points + z-buffer 32 px (human camera labels) | 679,152 | 0.799 | 0.376 | 0.876 | 0.569 |
| SalsaNext lidar labels only (no camera) | 7,663,235 | 0.889 | 0.586 | 0.914 | 0.754 |
| Anchor + lidar labels (all points) | 7,663,235 | 0.889 | 0.586 | 0.914 | 0.755 |
| Anchor + lidar labels outside the image | 7,625,462 | 0.890 | 0.588 | 0.914 | 0.757 |
| Anchor + lidar labels, weight 0.5 | 7,663,235 | 0.889 | 0.586 | 0.914 | 0.756 |
| Anchor + lidar labels weighted by confidence | 7,663,235 | 0.889 | 0.586 | 0.914 | 0.755 |
| Anchor + edge down-weighting (5 px, 0.3) | 679,152 | 0.798 | 0.377 | 0.876 | 0.570 |
| Anchor + range decay (20 m) | 679,152 | 0.798 | 0.377 | 0.876 | 0.569 |
| Anchor + weighted votes | 679,152 | 0.798 | 0.377 | 0.876 | 0.569 |
| Anchor + edge down-weighting + weighted votes | 679,152 | 0.798 | 0.378 | 0.876 | 0.571 |
| Anchor + lidar (confidence) + edge + weighted votes | 7,663,235 | 0.889 | 0.585 | 0.914 | 0.755 |


Frames neither network was trained on (00001 all, 00000 frames 1706-2846, 00002 frames 2158-4146), pooled; k = 1.

| Method | Labelled voxels | Acc (18 cl.) | mIoU (18 cl.) | Acc (4 groups) | mIoU (4 groups) |
|---|---:|---:|---:|---:|---:|
| Human camera labels, no visibility test | 694,952 | 0.816 | 0.289 | 0.904 | 0.506 |
| Human camera labels + z-buffer 32 px | 338,438 | 0.842 | 0.388 | 0.899 | 0.542 |
| SalsaNext lidar labels only | 4,167,485 | 0.823 | 0.395 | 0.865 | 0.579 |
| Human camera + z-buffer + lidar labels | 4,167,485 | 0.824 | 0.395 | 0.865 | 0.580 |
| Human camera + z-buffer + lidar outside the image | 4,143,846 | 0.824 | 0.399 | 0.865 | 0.581 |
| Human camera + z-buffer + lidar (confidence) | 4,167,485 | 0.825 | 0.395 | 0.866 | 0.582 |
| HRNet on the human-labelled frames, no visibility test | 692,776 | 0.805 | 0.282 | 0.897 | 0.512 |
| HRNet on all frames, no visibility test | 876,140 | 0.794 | 0.273 | 0.891 | 0.498 |
| HRNet on all frames + z-buffer 32 px | 408,534 | 0.811 | 0.370 | 0.884 | 0.538 |
| HRNet + z-buffer + lidar (confidence): no human labels | 4,167,485 | 0.824 | 0.395 | 0.866 | 0.583 |
| HRNet + z-buffer + lidar + edge + weighted votes: no human labels | 4,167,485 | 0.824 | 0.392 | 0.866 | 0.584 |

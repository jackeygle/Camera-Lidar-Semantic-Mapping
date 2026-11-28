Step 8, test sequences pooled. k = 1 and k = 3 (voxels with >= 3 label observations).

| Method | Voxels (k=1) | Acc (k=1) | mIoU (k=1) | Acc 4 groups (k=1) | Voxels (k=3) | Acc (k=3) |
|---|---:|---:|---:|---:|---:|---:|
| Human labels, points, no visibility test | 1,347,565 | 0.753 | 0.271 | 0.846 | 765,622 | 0.780 |
| HRNet on the same frames, points, no visibility test | 1,343,823 | 0.754 | 0.283 | 0.846 | 763,767 | 0.778 |
| HRNet on all frames, points, no visibility test | 1,734,591 | 0.744 | 0.286 | 0.836 | 1,071,302 | 0.768 |
| Human labels, points + z-buffer (32 px) | 679,152 | 0.799 | 0.376 | 0.876 | 429,223 | 0.817 |
| HRNet on the same frames, points + z-buffer (32 px) | 676,221 | 0.794 | 0.381 | 0.875 | 427,745 | 0.810 |
| HRNet on all frames, points + z-buffer (32 px) | 847,908 | 0.788 | 0.356 | 0.870 | 574,467 | 0.805 |
| Human labels, pixel rays (no occlusion) | 1,735,993 | 0.747 | 0.244 | 0.838 | 1,495,968 | 0.756 |
| HRNet on all frames, pixel rays (no occlusion) | 1,943,559 | 0.732 | 0.256 | 0.820 | 1,750,519 | 0.737 |
| Human labels, pixel rays depth-constrained | 739,227 | 0.730 | 0.248 | 0.842 | 487,221 | 0.753 |
| HRNet on all frames, pixel rays depth-constrained | 884,307 | 0.722 | 0.266 | 0.832 | 648,343 | 0.735 |

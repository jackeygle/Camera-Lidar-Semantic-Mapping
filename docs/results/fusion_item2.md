# Fusion item 2: separate camera / lidar-label counts

Held-out frames pooled (00001 all, 00000 1706-2846, 00002 2158-4146), k = 1. Camera region = voxels the camera-only map labels; outside = the voxels only the lidar labels reach.

## Camera labels: human

| Fusion | Voxels | Acc 4 groups | mIoU 4 groups | Acc 18 cl. | Acc 4 groups, camera region | Acc 4 groups, outside |
|---|---:|---:|---:|---:|---:|---:|
| Camera only | 338,438 | 0.899 | 0.542 | 0.842 | 0.899 | – |
| Joint vote, lidar weight 1 (confidence) | 4,167,485 | 0.866 | 0.582 | 0.825 | 0.891 | 0.864 |
| Joint vote, lidar weight 0.25 + weighted votes | 4,167,485 | 0.867 | 0.583 | 0.825 | 0.894 | 0.864 |
| Lidar only outside the camera FOV | 4,079,573 | 0.867 | 0.584 | 0.826 | 0.890 | 0.865 |
| Separate counts, camera priority | 4,167,485 | 0.867 | 0.589 | 0.824 | 0.899 | 0.864 |

## Camera labels: hrnet

| Fusion | Voxels | Acc 4 groups | mIoU 4 groups | Acc 18 cl. | Acc 4 groups, camera region | Acc 4 groups, outside |
|---|---:|---:|---:|---:|---:|---:|
| Camera only | 408,534 | 0.884 | 0.538 | 0.811 | 0.884 | – |
| Joint vote, lidar weight 1 (confidence) | 4,167,485 | 0.866 | 0.583 | 0.824 | 0.884 | 0.864 |
| Joint vote, lidar weight 0.25 + weighted votes | 4,167,485 | 0.866 | 0.584 | 0.824 | 0.883 | 0.864 |
| Lidar only outside the camera FOV | 4,092,992 | 0.867 | 0.585 | 0.825 | 0.881 | 0.865 |
| Separate counts, camera priority | 4,167,485 | 0.866 | 0.588 | 0.821 | 0.884 | 0.864 |


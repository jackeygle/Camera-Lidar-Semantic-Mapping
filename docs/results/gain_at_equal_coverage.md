Accuracy (18 classes) minus the accuracy of 'points, no visibility test, count fusion' at the same number of labelled voxels, in percentage points; '-' = outside the baseline's coverage range.

| Method | k | 00000 | 00002 | 00003 | 00004 |
|---|---:|---:|---:|---:|---:|
| Points, no visibility test, last label only | 1 | -0.1 | -1.5 | +0.6 | +0.8 |
| Points, no visibility test, last label only | 2 | - | - | - | - |
| Points, no visibility test, last label only | 4 | - | - | - | - |
| Points + z-buffer (16 px) | 1 | -0.6 | -1.0 | +3.7 | +3.1 |
| Points + z-buffer (16 px) | 2 | +0.3 | -0.8 | +4.0 | +3.1 |
| Points + z-buffer (16 px) | 4 | +0.6 | -0.9 | +3.0 | +2.4 |
| Points + z-buffer (32 px) | 1 | +0.3 | -1.4 | +5.1 | +5.1 |
| Points + z-buffer (32 px) | 2 | +1.1 | -1.4 | +4.8 | +4.7 |
| Points + z-buffer (32 px) | 4 | - | - | - | - |
| Points + map ray casting (margin 0.6 m + 10%) | 1 | -0.7 | -2.5 | +2.1 | +2.0 |
| Points + map ray casting (margin 0.6 m + 10%) | 2 | +0.1 | -1.9 | +3.1 | +2.5 |
| Points + map ray casting (margin 0.6 m + 10%) | 4 | +0.3 | -1.8 | +2.6 | +2.0 |
| Points + map ray casting (margin 0.6 m) | 1 | -0.6 | -4.5 | -0.3 | +0.2 |
| Points + map ray casting (margin 0.6 m) | 2 | +0.7 | - | +1.0 | +1.7 |
| Points + map ray casting (margin 0.6 m) | 4 | - | - | - | - |
| Pixel rays, all occupied voxels (no occlusion) | 1 | - | - | - | - |
| Pixel rays, all occupied voxels (no occlusion) | 2 | - | - | - | - |
| Pixel rays, all occupied voxels (no occlusion) | 4 | +1.5 | - | -2.0 | -1.0 |
| Pixel rays, first occupied voxel | 1 | -1.7 | -11.3 | -4.5 | -4.4 |
| Pixel rays, first occupied voxel | 2 | -0.7 | -12.3 | -4.8 | -4.6 |
| Pixel rays, first occupied voxel | 4 | - | -12.9 | -5.1 | -4.1 |
| Pixel rays, depth-constrained first voxel | 1 | -1.7 | -9.2 | -3.8 | -4.0 |
| Pixel rays, depth-constrained first voxel | 2 | -0.6 | -9.3 | -3.7 | -4.0 |
| Pixel rays, depth-constrained first voxel | 4 | - | -9.3 | -3.3 | -3.2 |

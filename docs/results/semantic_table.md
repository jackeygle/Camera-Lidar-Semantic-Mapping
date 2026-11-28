Test sequences 00000, 00002, 00003, 00004 pooled; GT voxels 7663235. k = 1 (every labelled voxel).

| Method | Labelled voxels | Coverage | Acc (18 cl.) | mIoU (18 cl.) | Acc (4 groups) | mIoU (4 groups) |
|---|---:|---:|---:|---:|---:|---:|
| Points, no visibility test, last label only | 1,347,565 | 17.6% | 0.752 | 0.271 | 0.848 | 0.498 |
| Points, no visibility test, count fusion | 1,347,565 | 17.6% | 0.753 | 0.271 | 0.846 | 0.492 |
| Points + z-buffer (16 px) | 916,813 | 12.0% | 0.777 | 0.305 | 0.864 | 0.533 |
| Points + z-buffer (32 px) | 679,152 | 8.9% | 0.799 | 0.376 | 0.876 | 0.569 |
| Points + map ray casting (margin 0.6 m + 10%) | 898,942 | 11.7% | 0.769 | 0.297 | 0.862 | 0.526 |
| Points + map ray casting (margin 0.6 m) | 645,548 | 8.4% | 0.770 | 0.316 | 0.863 | 0.533 |
| Pixel rays, all occupied voxels (no occlusion) | 1,735,993 | 22.7% | 0.747 | 0.244 | 0.838 | 0.466 |
| Pixel rays, first occupied voxel | 766,245 | 10.0% | 0.719 | 0.239 | 0.835 | 0.473 |
| Pixel rays, depth-constrained first voxel | 739,227 | 9.6% | 0.730 | 0.248 | 0.842 | 0.479 |

Same methods keeping only voxels with >= k label observations (acc 18 classes / labelled voxels):

| Method | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
|---|---:|---:|---:|---:|---:|---:|
| Points, no visibility test, last label only | 0.752 / 1348k | - | - | - | - | - |
| Points, no visibility test, count fusion | 0.753 / 1348k | 0.773 / 946k | 0.780 / 766k | 0.787 / 653k | 0.796 / 512k | 0.803 / 424k |
| Points + z-buffer (16 px) | 0.777 / 917k | 0.795 / 669k | 0.801 / 556k | 0.806 / 485k | 0.813 / 392k | 0.818 / 330k |
| Points + z-buffer (32 px) | 0.799 / 679k | 0.812 / 510k | 0.817 / 429k | 0.821 / 376k | 0.825 / 305k | 0.829 / 256k |
| Points + map ray casting (margin 0.6 m + 10%) | 0.769 / 899k | 0.790 / 659k | 0.797 / 546k | 0.802 / 475k | 0.809 / 381k | 0.814 / 319k |
| Points + map ray casting (margin 0.6 m) | 0.770 / 646k | 0.797 / 454k | 0.805 / 367k | 0.811 / 313k | 0.816 / 240k | 0.818 / 190k |
| Pixel rays, all occupied voxels (no occlusion) | 0.747 / 1736k | 0.753 / 1590k | 0.756 / 1496k | 0.759 / 1423k | 0.764 / 1308k | 0.769 / 1216k |
| Pixel rays, first occupied voxel | 0.719 / 766k | 0.729 / 606k | 0.735 / 514k | 0.743 / 450k | 0.756 / 363k | 0.768 / 303k |
| Pixel rays, depth-constrained first voxel | 0.730 / 739k | 0.744 / 578k | 0.753 / 487k | 0.763 / 425k | 0.777 / 341k | 0.789 / 285k |

# Camera–LiDAR Semantic Mapping for Off-Road Navigation

Semantic 3D voxel mapping for off-road robots. Camera semantic segmentation and LiDAR point labels are fused into a
probabilistic occupancy map ([ohm](https://github.com/csiro-robotics/ohm), CSIRO) with explicit occlusion handling,
multi-frame vote fusion, water detection, moving-object handling and a traversability cost map that a planner can use
directly. The same C++ core runs as offline tools and as a ROS 2 Humble node.

Developed and evaluated on [RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D) (Texas A&M, Clearpath Warthog with
Ouster OS1-64 LiDAR and Basler camera). RUGD, GOOSE, GOOSE-Ex and FinnWoodlands are used to train and test the
segmentation networks on other sites, seasons and platforms.

## Demo

[![Semantic voxel map in RViz](docs/demo.gif)](docs/demo.mp4)

*Semantic voxel map built from RELLIS-3D, shown in RViz with the camera image and label panels. Click for the full
video ([docs/demo.mp4](docs/demo.mp4)).*

## Contents

- [Pipeline](#pipeline)
- [Models](#models)
- [Method](#method)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Status and limitations](#status-and-limitations)

## Pipeline

```
camera ──image──▶ 2D segmentation (SegFormer / HRNet) ──label image────────────┐
                                                                                ▼
lidar ──scan───▶ 3D segmentation (SalsaNext) ──labelled points + confidence──▶ semantic mapper ──▶ semantic voxel map (RViz)
localisation ──TF map → lidar──────────────────────────────────────────────────▶   (ohm)      ──▶ traversability cost map
calibration ──static TF lidar → camera, camera_info────────────────────────────▶              ──▶ saved maps (.ohm, .bin)
```

Per LiDAR scan, the mapper:

1. integrates the scan into the occupancy map (ray casting, CPU or CUDA);
2. pairs the scan with the label image closest in time and motion-compensates between the two stamps through TF;
3. projects LiDAR points into the label image and keeps only the points the camera can actually see (z-buffer);
4. adds camera votes and LiDAR-label votes to each voxel's class histogram;
5. periodically builds a 2.5D traversability grid around the vehicle and publishes it.

## Models

### Camera (2D semantic segmentation)

All networks are trained on a **unified 9-class label set** so that different datasets can be mixed:
ground, grass, mud, water, bush, tree, static obstacle, dynamic (person/vehicle), sky. For navigation these are grouped
into **4 groups**: ground = {ground, grass, mud}, vegetation = {bush, tree}, water, obstacle = {static, dynamic}.
`scripts/prepare_seg_data.py` maps the RELLIS-3D, RUGD and GOOSE ontologies to these classes.

| Model | Role | Details |
|---|---|---|
| **HRNet-W48 + OCR** | Baseline | Released with the RELLIS-3D benchmark (RELLIS-only training, 19 outputs). Used for the first map experiments |
| **Mask2Former Swin-L** | Teacher | ADE20K-pretrained (Hugging Face), new 9-class query classifier, fine-tuned on RELLIS + RUGD |
| **DINOv2 ViT-L** + light decoder | Teacher | Light decoder on 4 intermediate ViT layers, fine-tuned on RELLIS + RUGD |
| **SegFormer-B5** | Teacher candidate | ADE20K-pretrained, new 9-class head |
| **SegFormer-B1 / B2** | Students (deployed) | Distilled from the teachers: cross-entropy on human labels + `T² · KL(teacher ‖ student)` on every pixel, plus unlabelled RELLIS frames that only get the distillation term |
| **SegFormer-B2 "winter" (S_b2_wf)** | **Default model** | Student trained on RELLIS + RUGD + GOOSE + FinnWoodlands forest-trail frames |

Zero-shot candidates (`scripts/zero_shot_teachers.py`): Mask2Former, OneFormer and SegFormer-B5 trained only on ADE20K,
with their 150 classes mapped to the 4 navigation groups, were scored on RELLIS before choosing teachers.
Training (`scripts/train_seg.py`): AdamW, warm-up + polynomial decay, bf16, random scale/crop/flip and colour jitter,
resumable across time-limited cluster jobs.

### LiDAR (3D semantic segmentation)

**SalsaNext**, the RELLIS-3D benchmark network (`scripts/segment_scans.py`). Each Ouster scan is projected to a
64 × 2048 range image (range, x, y, z, remission), segmented, and mapped back to points with KNN post-processing. Every
point gets a label and a confidence (softmax probability), which the mapper can use as a vote weight. LiDAR labels cover
360° and every scan, where the camera covers only its field of view.

### Mapping

| Component | Choice |
|---|---|
| Occupancy | ohm, 0.2 m voxels; plain log-odds or **NDT-OM** (keeps thin and partly seen obstacles); CPU or CUDA `GpuMap` |
| Semantic layer | Custom 48-byte ohm voxel layer: camera votes (18 classes), LiDAR votes (18 classes), water return counts |
| Ground and clearance | Height map from the occupancy map; sky rays mark free space above the canopy so overhead clearance is known |

## Method

**Camera–LiDAR association.** Two strategies are implemented:
`target:=points` projects LiDAR points into the label image; `target:=pixels` casts a ray from each camera pixel into
the voxel map and labels the voxel it hits.

**Occlusion (visibility) handling.** The camera and LiDAR see the scene from different positions, so a point behind a
tree trunk can land on a "tree" pixel. Options: `zbuffer` (build a depth image from the LiDAR points in cells of
`zb_cell` pixels and only accept points close to the nearest depth in their cell), `raycast` (check the map for an
occupied voxel between camera and point), and `raycast-depth` for pixel rays. The z-buffer with 32 px cells gave the
best accuracy (see Results).

**Multi-frame fusion.** Each voxel keeps per-class vote counts. With `lidar_store:=separate`, camera and LiDAR votes are
counted apart and the camera label wins wherever the camera has voted; LiDAR labels fill in the rest. This keeps the
camera's accuracy where it sees and adds 12× the labelled volume.

**Water.** The camera finds puddles but not their full extent. LiDAR intensity on water is very low (median 0.0014 on
water vs 0.0064 on grass at 5–12 m on RELLIS), but dark returns alone also fire on wet or shaded ground. So ground cells
within 1 m of camera water with ≥ 30 % dark returns become water; small isolated water regions are dropped.

**Moving objects.** Every person/vehicle vote stamps its voxel with the scan number. The cost map drops a
moving-labelled voxel only when it has not been seen as person/vehicle for 10 scans (1 s), and the map clears such
voxels with free-space updates. This removes the trails of people walking ahead while keeping the people standing in
front of the vehicle as obstacles.

**Traversability cost map** (`src/traversability.h`, ROS topic `/traversability`, `nav_msgs/OccupancyGrid`): per
0.2 m cell from ground height, slope, step height, overhead clearance against the vehicle height, vegetation type and
height, water and moving objects. Cost 0–90, 100 = lethal, −1 = unknown.

## Results

All numbers are voxel-level comparisons against the RELLIS-3D per-point ground truth, accumulated with the dataset
poses into a GT voxel map. The released HRNet and SalsaNext were trained on random frames from all sequences, so
results that use network labels are reported on **held-out frames** (sequence 00001, 00000 frames 1706–2846, 00002
frames 2158–4146) where marked. Full tables: [`docs/results/`](docs/results).

### Occlusion handling (human camera labels, test sequences 00000/00002/00003/00004)

| Method | Labelled voxels | Acc (18 classes) | mIoU (18 classes) | Acc (4 groups) | mIoU (4 groups) |
|---|---:|---:|---:|---:|---:|
| Points, no visibility test | 1,347,565 | 0.753 | 0.271 | 0.846 | 0.492 |
| Points + map ray casting | 898,942 | 0.769 | 0.297 | 0.862 | 0.526 |
| **Points + z-buffer (32 px)** | 679,152 | **0.799** | **0.376** | **0.876** | **0.569** |
| Pixel rays, depth-constrained | 739,227 | 0.730 | 0.248 | 0.842 | 0.479 |

![Accuracy vs coverage](docs/coverage_curves.png)

*Accuracy against the number of labelled voxels when keeping only voxels with at least k observations (k = 1 … 8).
The z-buffer curves lie above the others at every coverage.*

### Camera + LiDAR fusion (held-out frames, 4 navigation groups)

| Fusion | Labelled voxels | Acc | mIoU | Acc inside the camera region |
|---|---:|---:|---:|---:|
| Camera only (human labels + z-buffer) | 338,438 | 0.899 | 0.542 | 0.899 |
| Joint vote, LiDAR weight 1 | 4,167,485 | 0.866 | 0.582 | 0.891 |
| **Separate counts, camera priority** | 4,167,485 | 0.867 | **0.589** | **0.899** |

### Segmentation networks in the 3D map (held-out frames, camera + LiDAR, 4 groups)

| Camera labels | mIoU | ground | vegetation | water | obstacle |
|---|---:|---:|---:|---:|---:|
| Human labels (reference) | 0.589 | 0.590 | 0.836 | 0.132 | 0.799 |
| HRNet + OCR (RELLIS only) | 0.588 | 0.587 | 0.836 | 0.129 | 0.800 |
| DINOv2 teacher | 0.591 | 0.588 | 0.836 | 0.139 | 0.800 |
| SegFormer-B1 student | 0.591 | 0.588 | 0.836 | 0.139 | 0.800 |
| **SegFormer-B2 winter (default)** | **0.592** | 0.588 | 0.836 | **0.142** | 0.800 |

On RELLIS all networks reach the human-label reference in the map. The difference is on other sites: the RELLIS-only
HRNet drops to 4-group mIoU 0.18 on RUGD and 0.11 on GOOSE. On the FinnWoodlands lake-shore frames, which no model was
trained on, 4-group accuracy goes from 0.685 (B2 student) to 0.795 with the winter training data.

### Water and moving objects

| Water IoU (traversability grid) | 00000 | 00001 |
|---|---:|---:|
| Camera water only | 0.349 | 0.161 |
| **+ LiDAR intensity growth** | **0.425** | **0.208** |

| Cost map rule for people/vehicles | Driven path marked lethal (00000 / 00001) | People present kept as obstacles (00000 / 00001) |
|---|---:|---:|
| Drop all moving-class voxels | 5.0 % / 5.0 % | 12.2 % / 12.4 % |
| Keep all | 31.7 % / 33.7 % | 92.3 % / 94.2 % |
| **Drop only stale moving voxels + map clearing** | **5.0 % / 5.0 %** | **92.2 % / 94.0 %** |

### Speed (RELLIS, 131 k points per scan)

| Configuration | CPU (1 core) | GPU occupancy (V100) |
|---|---:|---:|
| Points + z-buffer + sky rays | – | 61 ms/scan |
| NDT occupancy model | ~900 ms/scan | ~200 ms/scan |
| HRNet + OCR, 1920 × 1200, fp16 | – | ~300 ms/image |
| SalsaNext | – | ~85 ms/scan |

The LiDAR runs at 10 Hz, so real-time mapping needs the GPU build. More in [DEPLOYMENT.md](DEPLOYMENT.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | C++ core: `semantic_mapper.h` (association, occlusion, fusion), `semantic_layer.h` (voxel vote layer), `camera.h` (projection), `traversability.h` (cost map); offline tools `build_semantic_map`, `build_costmap`, `build_occupancy`, `export_voxels` |
| `ros2_ws/src/rsm_ros/` | ROS 2 package: `semantic_mapper_node`, `segmentation_node.py` (camera), `lidar_segmentation_node.py`, `rellis_player.py` (replays RELLIS as ROS topics), `map_viewer.py`, launch files and RViz configs |
| `scripts/` | Python: dataset preparation (`prepare_*.py`), training (`train_seg.py`, `seg_models.py`), inference (`segment_images.py`, `segment_scans.py`), evaluation (`evaluate_semantic.py`, `eval_costmap.py`, `eval_seg.py`), water analysis, summaries and plots |
| `jobs/` | Slurm jobs and experiment lists used on the Aalto Triton cluster |
| `docs/results/` | Full result tables |
| `DEPLOYMENT.md` | Build, run and tune the mapper on a vehicle: parameters, timings, field-test checklist |
| `env.sh`, `view_map.sh` | Environment and RViz viewer used on Triton (cluster paths) |

## Getting started

### Dependencies

- C++17 compiler, CMake ≥ 3.16, glm, Eigen, TBB, libpng
- [ohm](https://github.com/csiro-robotics/ohm), cloned into `third_party/ohm` (`ros2_ws/src/ohm` links to it)
- ROS 2 Humble for the online node
- Python 3, PyTorch, Hugging Face `transformers`, OpenCV, NumPy, SciPy
- For HRNet and SalsaNext: the [RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D) benchmark code in `third_party/RELLIS-3D`
- Optional: CUDA for GPU occupancy

```bash
git clone https://github.com/jackeygle/Camera-Lidar-Semantic-Mapping.git
cd Camera-Lidar-Semantic-Mapping
git clone https://github.com/csiro-robotics/ohm.git third_party/ohm
git clone https://github.com/unmannedlab/RELLIS-3D.git third_party/RELLIS-3D
```

### Data

Datasets and trained weights are not included. Download RELLIS-3D (LiDAR scans with labels, poses, camera images,
labels and calibration) and place the sequences under `data/rellis/00000` … `data/rellis/00004`
(`scripts/download_rellis.py` and `scripts/extract_rellis.py` help). RUGD, GOOSE, GOOSE-Ex and FinnWoodlands are only
needed to train or evaluate the segmentation networks (`scripts/prepare_*.py`).

### Build and run

```bash
cd ros2_ws
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DOHM_FEATURE_CUDA=OFF -DOHM_FEATURE_OPENCL=OFF -DOHM_FEATURE_HEIGHTMAP_IMAGE=OFF \
  -DOHM_FEATURE_PDAL=OFF -DOHM_FEATURE_TEST=OFF \
  "-DCMAKE_CXX_FLAGS=-include utility -include cstdint -include limits -include stdexcept"
source install/setup.bash

# Replay a RELLIS-3D sequence through the mapper and show it in RViz
ros2 launch rsm_ros rellis_demo.launch.py seq_dir:=<path>/data/rellis/00001 occlusion:=zbuffer
rviz2 -d src/rsm_ros/rviz/semantic_map.rviz
```

For the GPU build, the recommended parameters and the online segmentation nodes, see [DEPLOYMENT.md](DEPLOYMENT.md).

## Status and limitations

- Developed and validated offline and in ROS 2 replay on RELLIS-3D; **not yet run on a real vehicle**.
- Segmentation trained mainly on RELLIS, RUGD and GOOSE; expect lower accuracy on new terrain until a few hundred
  local frames are labelled for fine-tuning.
- The online pipeline runs at about 1.5 Hz with CPU occupancy; real time (10 Hz) needs the CUDA occupancy build.

## Acknowledgements

- [ohm](https://github.com/csiro-robotics/ohm) by CSIRO Robotics for occupancy mapping
- [RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D) by Texas A&M University for the dataset, HRNet + OCR and SalsaNext benchmarks
- RUGD, GOOSE / GOOSE-Ex and FinnWoodlands datasets
- Computing resources of the Aalto University Science-IT project (Triton cluster)

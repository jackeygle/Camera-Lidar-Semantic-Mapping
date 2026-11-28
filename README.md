# Camera–LiDAR Semantic Mapping

Semantic 3D voxel mapping for off-road robots. Camera semantic segmentation and LiDAR point labels are fused into a
probabilistic occupancy map ([ohm](https://github.com/csiro-robotics/ohm)), with occlusion handling, multi-frame
fusion, water and dynamic-object handling, and a traversability cost map for navigation. Developed and evaluated
offline on [RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D), with GOOSE, RUGD and FinnWoodlands used for
segmentation training and cross-domain tests. Runs both as offline C++ tools and as a ROS 2 (Humble) node.

## Demo

<!-- Drag the demo MP4 here when editing this file on GitHub (max 10 MB on a free plan), or link a YouTube video. -->

*Demo video coming soon.*

## Pipeline

```
camera ──image──▶ segmentation_node.py ──labels (mono8)───────────────┐
                                                                       ▼
lidar ──points──▶ lidar_segmentation_node.py ──labelled_points───▶ semantic_mapper_node ──▶ /semantic_voxels (RViz)
localisation ──TF map → lidar─────────────────────────────────────▶        │          ──▶ /traversability (OccupancyGrid)
calibration ──static TF lidar → camera, camera_info────────────────▶        ┘              map files on exit
```

Main features:

- **Camera–LiDAR association**: LiDAR points projected into the label image (`target:=points`), or semantic rays cast
  from camera pixels into the voxel map (`target:=pixels`).
- **Occlusion handling**: z-buffer or ray-cast visibility tests, so points behind a tree do not inherit the tree label.
- **Multi-frame fusion**: per-class vote counts per voxel; camera and LiDAR votes can be stored separately with camera
  priority (`lidar_store:=separate`).
- **Occupancy models**: plain ohm log-odds or NDT-OM, on CPU or GPU (CUDA).
- **Traversability cost map**: slope, step, clearance, vegetation height, water and dynamic objects (people, vehicles).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | C++ core (`semantic_mapper.h`, `semantic_layer.h`, `camera.h`, `traversability.h`) and offline tools (`build_semantic_map`, `build_costmap`, `build_occupancy`, `export_voxels`) |
| `ros2_ws/src/rsm_ros/` | ROS 2 package: mapper node, segmentation nodes, RELLIS player, launch files, RViz configs |
| `scripts/` | Python: data preparation, segmentation training and inference, evaluation, plots |
| `jobs/` | Slurm jobs and test scripts used on the Triton cluster (Aalto) |
| `cmake/` | CMake helper (glm shim for ohm) |
| `env.sh`, `view_map.sh` | Environment setup and RViz viewer used on Triton (paths are cluster-specific) |
| `DEPLOYMENT.md` | How to build, run and tune the mapper on a vehicle, timings and known limitations |

## Getting started

### Dependencies

- C++17 compiler, CMake ≥ 3.16, glm, Eigen, TBB, libpng
- [ohm](https://github.com/csiro-robotics/ohm) (cloned into `third_party/ohm`; `ros2_ws/src/ohm` is a symlink to it)
- ROS 2 Humble for the online node
- Python 3 with PyTorch for segmentation and evaluation
- Optional: CUDA for GPU occupancy

```bash
git clone https://github.com/jackeygle/camera-lidar-semantic-mapping.git
cd camera-lidar-semantic-mapping
git clone https://github.com/csiro-robotics/ohm.git third_party/ohm
```

### Data

Datasets are not included. Download RELLIS-3D (LiDAR scans, labels, poses, camera images and calibration) from the
[RELLIS-3D repository](https://github.com/unmannedlab/RELLIS-3D) and place sequences under `data/rellis/00000` …
`data/rellis/00004`. `scripts/download_rellis.py` and `scripts/extract_rellis.py` help with this. GOOSE, RUGD and
FinnWoodlands are only needed for segmentation training and cross-domain evaluation (see the `prepare_*.py` scripts).

### Build and run

See [DEPLOYMENT.md](DEPLOYMENT.md) for the full colcon build (CPU and GPU), node parameters and recommended settings.
`ros2_ws/build.sh` and `ros2_ws/build_gpu.sh` are the build scripts used inside the Apptainer containers.

```bash
cd ros2_ws
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DOHM_FEATURE_CUDA=OFF -DOHM_FEATURE_OPENCL=OFF -DOHM_FEATURE_HEIGHTMAP_IMAGE=OFF \
  -DOHM_FEATURE_PDAL=OFF -DOHM_FEATURE_TEST=OFF \
  "-DCMAKE_CXX_FLAGS=-include utility -include cstdint -include limits -include stdexcept"
source install/setup.bash
ros2 launch rsm_ros rellis_demo.launch.py seq_dir:=<path>/data/rellis/00001
```

## Status

Developed and validated offline on RELLIS-3D; not yet run on a real vehicle. See the "Known limitations" section of
[DEPLOYMENT.md](DEPLOYMENT.md).

## Acknowledgements

- [ohm](https://github.com/csiro-robotics/ohm) by CSIRO Robotics for occupancy mapping
- [RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D) by Texas A&M University for the dataset and segmentation benchmarks
- Computing resources of the Aalto Science-IT project (Triton cluster)

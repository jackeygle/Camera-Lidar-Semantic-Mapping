# Deploying the semantic mapper on a vehicle

Status: developed and validated offline on RELLIS-3D (Triton). Not yet run on a real vehicle. Items marked
**[vehicle]** depend on the actual hardware and still need to be decided or tested there.

## 1. What runs on the vehicle

```
camera ──image──▶ segmentation_node.py ──labels (mono8, same stamp)─────────┐
                                                                             ▼
lidar ──points──▶ lidar_segmentation_node.py ──labelled_points (+label, conf)─▶ semantic_mapper_node ──▶ /semantic_voxels (rviz)
localisation ──TF map → lidar───────────────────────────────────────────────▶        │          ──▶ /traversability (nav_msgs/OccupancyGrid)
calibration ──static TF lidar → camera, camera_info────────────────────────▶        ┘              map files on exit
```

| Input | Topic / frame | Notes |
|---|---|---|
| Lidar scan | `points` (`sensor_msgs/PointCloud2`, x y z float32) | Keep the driver's **organised** order and no-return points (zeros or NaN) if `sky_free` is used. With lidar segmentation, subscribe the mapper to `labelled_points` (same cloud plus `label` uint16 and `conf` uint8). |
| Label image | `labels` (`sensor_msgs/Image`, `mono8`) | RELLIS class ids. Header stamp = stamp of the camera image it was computed from. |
| Camera intrinsics | `camera_info` (`sensor_msgs/CameraInfo`) | `k` and `plumb_bob` `d`; frame id = camera frame. |
| Vehicle pose | TF `map_frame` → lidar frame at scan time | From GNSS/INS, lidar odometry (e.g. KISS-ICP, FAST-LIO) or SLAM. **[vehicle]** |
| Extrinsic | static TF lidar frame → camera frame | From your own camera–lidar calibration. **[vehicle]** |

## 2. Build

The core (`src/semantic_mapper.h`) is shared by the offline tools and the ROS node.

```bash
# ROS 2 Humble workspace: ohm (third_party/ohm) + rsm_ros
cd ros2_ws
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DOHM_FEATURE_CUDA=ON -DOHM_FEATURE_OPENCL=OFF -DOHM_CUDA_ARCHITECTURES=<arch> \
  -DOHM_FEATURE_HEIGHTMAP_IMAGE=OFF -DOHM_FEATURE_PDAL=OFF -DOHM_FEATURE_TEST=OFF \
  -DRSM_WITH_GPU=ON \
  "-DCMAKE_CXX_FLAGS=-include utility -include cstdint -include limits -include stdexcept"
```

* `<arch>`: 87 for Jetson AGX Orin, 86 for RTX 30xx, 89 for RTX 40xx, 80 for A100. **[vehicle]**
* Without an NVIDIA GPU use `-DOHM_FEATURE_CUDA=OFF -DRSM_WITH_GPU=OFF` (CPU only, see timings below).
* The `-include` flags work around missing standard includes in ohm (2023) with GCC ≥ 11.
* On Triton (no native ROS) the same build runs in `containers/ros_humble_dev.sif` via `ros2_ws/build.sh`
  (CPU only; that container has no CUDA toolkit).

## 3. Run

```bash
ros2 run rsm_ros segmentation_node.py --ros-args \
  -p hrnet_dir:=<RELLIS-3D>/benchmarks/HRNet-Semantic-Segmentation-HRNet-OCR \
  -p weights:=<data>/models/hrnet_ocr_rellis/best.pth -p scale:=0.5 \
  -r image:=/camera/image_raw -r labels:=/camera/labels

ros2 run rsm_ros semantic_mapper_node --ros-args \
  -p gpu:=true -p sky_free:=1 -p beam_dirs_path:=<beam table, see 5.3> \
  -p target:=points -p occlusion:=zbuffer -p zb_cell:=32 -p zb_tol_rel:=0.1 \
  -p local_radius:=60.0 -p map_frame:=map -p output_prefix:=/data/maps/run1 \
  -r points:=/ouster/points -r labels:=/camera/labels -r camera_info:=/camera/camera_info
```

Parameters (defaults in brackets): `res` [0.2 m], `min_range` [2 m], `max_range` [40 m], `label_range` [30 m],
`target` points|pixels, `occlusion` none|zbuffer|raycast (points) or none|raycast|raycast-depth (pixels),
`fusion` count|last, `zb_cell` [8 px], `zb_tol_abs` [0.5 m], `zb_tol_rel` [0.05], `sky_free` 0|1|2, `gpu`,
`local_radius` [0 = keep everything], `cull_every` [25 scans], `label_stamp_tolerance` [0.05 s],
`max_label_wait` [0.5 s], `motion_compensation` [true], `publish_every` [20 scans].
Lidar labels: `use_point_labels` [true], `lidar_weight` [1.0; 0.25 recommended], `lidar_mode` all|outside|outside_fov,
`lidar_use_conf` [false; true recommended], `weighted_votes` [false; true recommended with lidar labels],
`lidar_store` joint|separate [joint; **separate recommended**: camera and lidar votes are counted apart and the camera
wins wherever it has `min_camera` [1] votes, so lidar labels add coverage without changing what the camera saw],
`water_dark` [0 = off; RELLIS Ouster 0.002, **set from your lidar's intensity scale**: the intensity below which a
ground return at `water_rmin`..`water_rmax` [4..12 m] counts as dark], `dynamic_hold` [0 = off; 10 scans
recommended: voxels labelled person/vehicle that were not labelled so for this many scans are cleared in the map
itself, `dynamic_misses` [20] free updates per scan].
Cost map (`/traversability`, 0..90 cost, 100 lethal, -1 unknown; people and vehicles removed): `costmap_every`
[0 = off; 10 = once per second at 10 Hz], `costmap_half_size` [20 m], `vehicle_height` [1.5 m, set your vehicle],
`ground_clearance` [0.3 m], `max_slope_deg` [20], `max_step` [0.3 m], `max_bush` [1.0 m], `remove_dynamic` [true;
with `dynamic_hold` > 0 only moving voxels without a person/vehicle vote in the last `dynamic_hold` scans are dropped.
**Set `dynamic_hold` (10)**: without it every person/vehicle voxel is dropped, including the people standing in front
of the vehicle right now (on RELLIS only 12 % of their points stayed obstacles; with it 92–94 %, and the driven path
stays as free of trails as before)], `max_grass` [0 = off; 1.0 makes grass taller than 1 m lethal], `water_share` [0.3] and
`water_grow` [1 m]: ground with at least this share of dark returns within `water_grow` of camera water is water too.
`min_water_cells` [0 = off; 10 recommended, 0.4 m² at 0.2 m cells]: smaller water regions are dropped (on held-out
RELLIS frames false regions 11/20 -> 3/10 with B2 labels, no puddle lost; 20 regions only, threshold picked on them).
A puddle first seen from afar counts as water once enough of it is mapped.
The point cloud needs a float32 `intensity` field for the water cue.
The C++ cost map agrees with the offline Python analysis on 99.9 % of the lethal/traversable decisions
(sequence 00001); the node's grid is byte-identical to `build_costmap` on the same map and centre.

The settings above are the best on RELLIS (see README). Re-check them on your own data.

## 4. Timing (RELLIS, 131 k points per scan)

| Configuration | CPU (Xeon E5-2698 v4, 1 core) | GPU occupancy (V100) |
|---|---:|---:|
| points, no visibility test | 240 ms/scan | 43 ms/scan |
| points + sky rays | 569 ms/scan | 62 ms/scan |
| points + z-buffer + sky rays | – | 61 ms/scan |
| pixel rays depth-constrained + sky rays | – | 92 ms/scan |
| HRNet+OCR segmentation, 1920×1200, fp16 | – | ~300 ms/image (V100, batch 4) |
| SalsaNext lidar segmentation | – | ~85 ms/scan (V100) |
| Cost map, 40 m × 40 m window, every 10 scans | 170–270 ms | (CPU) |

The lidar runs at 10 Hz, so mapping needs ≤ 100 ms/scan: only the GPU build is fast enough. Segmentation does not
need to keep up with every frame (unlabelled scans still update occupancy), but HRNet-W48 is heavy; on embedded
hardware use `scale:=0.5` or a lighter network. **[vehicle]** Measure on the target computer; mapping and
segmentation share its GPU.

## 5. Checklist before the field test

1. **Calibration.** Camera intrinsics + distortion, and the lidar → camera extrinsic. Check it like
   `scripts/check_calibration.py`: project lidar points into the image and look at edges (tree trunks, poles).
2. **Time stamps.** Camera and lidar stamps must share a clock (PTP or driver host time). The mapper pairs each scan
   with the nearest label image within `label_stamp_tolerance` and compensates the motion between the two stamps
   through TF. Tested with 0.3 s segmentation latency and ±20 ms stamp jitter: all frames paired, accuracy change
   −0.001.
3. **Beam directions for sky rays.** `sky_free` needs the fixed direction of every point index of an organised
   scan. For an Ouster it can be rebuilt from recorded scans exactly like `scripts/make_beam_table.py` (works for any
   sensor whose point *i* always has the same direction). Without it set `sky_free:=0`: then the space above the
   canopy stays "unobserved" (no clearance information there).
4. **Localisation.** The map is only as good as the pose: verify TF `map → lidar` is smooth and has no jumps.
5. **Domain shift.** The network was trained on RELLIS (Texas, 2020). Expect lower accuracy elsewhere, especially on
   classes RELLIS rarely shows. Collect and label a few hundred frames of the test site to check (and fine-tune if
   needed).
6. **Record everything** (`ros2 bag record` of points, image, camera_info, tf, tf_static). Replaying bags through the
   same launch is how to debug offline; the RELLIS player (`rellis_player.py`) shows the expected message layout.
7. **Memory.** Use `local_radius` on long drives (regions farther away are dropped together with their labels).

## 6. Known limitations

* The full online pipeline runs on Triton (`containers/ros_humble_seg.sif` with `--nv`, `launch/rellis_live.launch.py`,
  `jobs/ros_e2e.sh`): image node 120 ms, lidar node 90 ms on a V100, mapper occupancy 640 ms per scan on the CPU. The
  mapper limits the rate to about 1.5 Hz until GPU occupancy is built into the ROS workspace.
* Both released networks were trained on RELLIS only and fail on other sites (HRNet 4-group mIoU: 0.74 on unseen
  RELLIS frames, 0.18 on RUGD, 0.11 on GOOSE). Replacing them is the current work (teacher models, then distillation).
* GPU occupancy (ohm GpuMap) differs slightly from the CPU result: 97.7 % IoU of occupied voxels on 500 RELLIS
  frames, identical semantic labels, same precision against GT.
* No rviz screenshot yet: Triton has no display. `rviz/semantic_map.rviz` is provided.

## Occupancy model: NDT (2026-11-18)

Mapper parameter `occupancy_model` = `occupancy` (plain ohm log-odds) | `ndt` (NDT-OM, `ndt_sensor_noise` 0.05 m).
NDT keeps thin / partly seen obstacles that grazing rays erode in the plain model: obstacle recall (lethal share of GT
hard obstacles 0.3-1.5 m above ground) 0.60 -> 0.69-0.70 on 00000 and 00001, people present kept 80-82 % -> 85-86 %,
driven path marked lethal 5.0 % -> 5.1-5.5 %. Labels are unchanged.

Speed per scan (V100, 00001 first 800 frames, offline tool): CPU NDT ~900 ms, GPU NDT ~200 ms, GPU plain ~95 ms.
GPU -> CPU copies only the occupancy layer (`sync()`); `save` copies all layers. Use NDT with `gpu:=true`
(`view_map.sh` does so with RSM_GPU=1, replay 5 frames/s; RSM_OCC=occupancy for the plain model).
Checked in ROS on a V100 node: "GPU ndt" in the startup line, 121 of 121 scans processed at 5 frames/s.

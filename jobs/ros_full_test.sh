#!/bin/bash
# ROS pipeline with camera + lidar labels and the cost map vs the offline tools (frames 0..LAST).
SEQ=${1:-00001}; LAST=${2:-199}
ROOT=/scratch/work/zhangx29/rellis_semantic_mapping; OUT=$ROOT/outputs/dev/ros; mkdir -p $OUT
cd $ROOT
apptainer exec --bind /scratch containers/ros_humble_dev.sif bash -c "
source /opt/ros/humble/setup.bash; source $ROOT/ros2_ws/install/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=\$((RANDOM % 100 + 1))
ros2 launch rsm_ros rellis_demo.launch.py seq_dir:=$ROOT/data/rellis/$SEQ last:=$LAST rate:=4.0 sky_free:=1 \
  beam_dirs_path:=$ROOT/data/rellis/ouster_beam_dirs.bin output_prefix:=$OUT/full_${SEQ}_$LAST occlusion:=zbuffer \
  point_label_dir:=os1_cloud_node_salsanext costmap_every:=10" 2>&1 | grep -E "semantic_mapper\]: (scans|saved|cost)|ERROR|error"
source env.sh >/dev/null 2>&1
build/rsm/build_semantic_map $RSM_DATA/$SEQ $OUT/fullcli_${SEQ}_$LAST --last $LAST --target points --occlusion zbuffer \
  --zb-cell 32 --zb-tol-rel 0.1 --lidar-labels os1_cloud_node_salsanext --lidar-conf 1 --lidar-weight 0.25 \
  --weighted-votes 1 --sky-free 1 | tail -1
cd scripts && OMP_NUM_THREADS=1 python3 - <<PY
import numpy as np, re, subprocess
from evaluate_semantic import REC
a = np.fromfile("$OUT/full_${SEQ}_${LAST}_semantic.bin", dtype=REC)
b = np.fromfile("$OUT/fullcli_${SEQ}_${LAST}_semantic.bin", dtype=REC)
print("semantic records ROS", len(a), "offline", len(b))
if len(a) == len(b) and np.array_equal(a["xyz"], b["xyz"]):
    print("  different MAP label", int((a["count"].argmax(1) != b["count"].argmax(1)).sum()),
          "; occupied/free flips", int(((a["p_occ"] >= 0.5) != (b["p_occ"] >= 0.5)).sum()))
# cost map: node's final grid vs build_costmap on the node's saved map, same centre
log = open("$ROOT/logs/ros_full_test.log").read()
m = re.findall(r"around \(([-\d.]+), ([-\d.]+), ([-\d.]+)\)", log)
print("node cost map centre", m[-1] if m else None)
PY

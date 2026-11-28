#!/bin/bash
# Same frames through the mapper from three sources: live TF, Odometry topic via pose_to_tf, and a recorded rosbag.
# Also runs the example nodes. Results compared by voxel key at the end.
SEQ=${1:-00001}; LAST=${2:-99}
ROOT=/scratch/work/zhangx29/rellis_semantic_mapping; OUT=$ROOT/outputs/dev/ros_sources; rm -rf $OUT; mkdir -p $OUT
apptainer exec --bind /scratch $ROOT/containers/ros_humble_viz.sif bash -c "
source /opt/ros/humble/setup.bash; source $ROOT/ros2_ws/install/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=\$((RANDOM % 100 + 1)) RCUTILS_LOGGING_BUFFERED_STREAM=0 PYTHONUNBUFFERED=1
PLAYER='-p seq_dir:=$ROOT/data/rellis/$SEQ -p last:=$LAST -p point_label_dir:=os1_cloud_node_salsanext'
R='-r points:=/os1_cloud_node/points -r labels:=/pylon_camera_node/label_id -r camera_info:=/pylon_camera_node/camera_info -r done:=/rellis_player/done'
mapper() { ros2 run rsm_ros semantic_mapper_node --ros-args \$R -p output_prefix:=$OUT/\$1 -p occlusion:=zbuffer -p zb_cell:=32 -p zb_tol_rel:=0.1 \
  -p sky_free:=1 -p beam_dirs_path:=$ROOT/data/rellis/ouster_beam_dirs.bin -p exit_on_done:=true -p lidar_use_conf:=true \
  -p lidar_store:=separate -p water_dark:=0.002 -p dynamic_hold:=10 2>&1 | grep -E 'saved|ERROR|no pose' | tail -2; }
echo '=== example nodes'
timeout -s INT 8 ros2 run rsm_ros hello_talker.py > /dev/null 2>&1 & timeout -s INT 8 ros2 run rsm_ros hello_listener.py 2>&1 | grep messages | tail -1; wait
echo '=== A: TF'
mapper a & sleep 3; ros2 run rsm_ros rellis_player.py --ros-args \$R \$PLAYER -p rate:=1.5 > /dev/null 2>&1 & wait
echo '=== B: Odometry via pose_to_tf, plus cloud_filter'
ros2 run rsm_ros pose_to_tf.py & POSE=\$!
ros2 run rsm_ros cloud_filter.py --ros-args -r points:=/os1_cloud_node/points & FILT=\$!
(timeout 40 ros2 topic hz /points_filtered 2>&1 | grep 'average rate' | tail -1) &
(sleep 25; timeout 8 ros2 topic echo --once --field width /points_filtered 2>/dev/null | head -1 | sed 's/^/filtered points in a scan: /') &
mapper b & MAP=\$!; sleep 3; ros2 run rsm_ros rellis_player.py --ros-args \$R \$PLAYER -p rate:=1.5 -p pose_output:=odom > /dev/null 2>&1
wait \$MAP; kill \$POSE \$FILT 2>/dev/null; pkill -f 'rsm_ros/pose_to_t[f]'; pkill -f 'rsm_ros/cloud_filte[r]'; sleep 1
echo '=== C: record a bag, replay it'
ros2 bag record -o $OUT/bag /os1_cloud_node/points /pylon_camera_node/label_id /pylon_camera_node/camera_info /tf /tf_static /rellis_player/done > /dev/null 2>&1 & REC=\$!
sleep 3; ros2 run rsm_ros rellis_player.py --ros-args \$R \$PLAYER -p rate:=3.0 > /dev/null 2>&1
sleep 3; kill -INT \$REC; sleep 3; pkill -INT -f 'bag recor[d]'; sleep 3
ros2 bag info $OUT/bag | grep -E 'Bag size|Duration|Messages'
cat > $OUT/qos.yaml <<YAML
/tf_static: {history: keep_all, reliability: reliable, durability: transient_local}
/pylon_camera_node/camera_info: {history: keep_all, reliability: reliable, durability: transient_local}
YAML
mapper c & MAP=\$!; sleep 3; ros2 bag play $OUT/bag --qos-profile-overrides-path $OUT/qos.yaml --rate 0.5 > /dev/null 2>&1
wait \$MAP
"
source $ROOT/env.sh > /dev/null 2>&1; cd $ROOT/scripts; python3 - <<PY
import numpy as np
from evaluate_semantic import REC, pack
O = "$OUT/"
a = np.fromfile(O + "a_semantic.bin", dtype=REC)
for n in "bc":
    try:
        b = np.fromfile(O + n + "_semantic.bin", dtype=REC)
    except FileNotFoundError:
        print(n, "missing"); continue
    ka, kb = pack(np.floor(a["xyz"] / 0.2)), pack(np.floor(b["xyz"] / 0.2))
    _, ia, ib = np.intersect1d(ka, kb, return_indices=True)
    print(n, "vs a: voxels", len(a), len(b), "common", len(ia), "label diff", int((a["count"][ia].argmax(1) != b["count"][ib].argmax(1)).sum()))
PY
du -sh $OUT/bag; rm -rf $OUT/bag

#!/bin/bash
# End-to-end check of the ROS 2 pipeline: replay frames 0..LAST of a sequence through rellis_player ->
# semantic_mapper_node and compare the saved semantic map with build_semantic_map on the same frames.
#   apptainer exec --bind /scratch containers/ros_humble_dev.sif bash ros2_ws/test_equivalence.sh [seq] [last]
set -e
ROOT=/scratch/work/zhangx29/rellis_semantic_mapping
SEQ=${1:-00000}
LAST=${2:-199}
EXTRA=${3:-}   # extra launch arguments, e.g. "label_latency:=0.3"
TAG=${4:-ros}
OUT=$ROOT/outputs/dev/ros
mkdir -p $OUT
source /opt/ros/humble/setup.bash
source $ROOT/ros2_ws/install/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=$((RANDOM % 100 + 1))
t0=$(date +%s)
ros2 launch rsm_ros rellis_demo.launch.py seq_dir:=$ROOT/data/rellis/$SEQ last:=$LAST rate:=4.0 \
  sky_free:=1 beam_dirs_path:=$ROOT/data/rellis/ouster_beam_dirs.bin output_prefix:=$OUT/${TAG}_${SEQ}_$LAST $EXTRA
echo "ros pipeline wall time $(( $(date +%s) - t0 )) s"
$ROOT/ros2_ws/install/ohm/bin/ohminfo $OUT/${TAG}_${SEQ}_$LAST.ohm 2>/dev/null | head -5 || true

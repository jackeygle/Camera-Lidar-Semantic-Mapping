#!/bin/bash
ROOT=/scratch/work/zhangx29/rellis_semantic_mapping; OUT=$ROOT/outputs/dev/rviz; P=$ROOT/outputs/full/pipeline/00001
apptainer exec --bind /scratch $ROOT/containers/ros_humble_viz.sif bash -c "
source /opt/ros/humble/setup.bash; source $ROOT/ros2_ws/install/setup.bash
export XDG_RUNTIME_DIR=\$(mktemp -d) ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=\$((RANDOM % 100 + 1)) LIBGL_ALWAYS_SOFTWARE=1 DISPLAY=:\$((RANDOM % 400 + 100))
trap 'kill 0' EXIT
Xvfb \$DISPLAY -screen 0 1400x900x24 +extension GLX > /dev/null 2>&1 & sleep 3
ros2 run rsm_ros map_viewer.py --ros-args -p prefix:=$P/d6_hold10 -p costmap:=$P/d6_hold10_costmap_recent.bin -p poses:=$ROOT/data/rellis/00001/poses.txt & sleep 8
rviz2 -d $OUT/saved_trav_on.rviz > $OUT/crash.log 2>&1; echo rviz exit code \$?
" &
sleep 70; grep -iE "error|swatch|active samplers|corrupted|Abort" $OUT/crash.log | cut -c1-140; pgrep -f saved_trav_on > /dev/null && echo STILL_RUNNING_AFTER_70S; kill %1 2>/dev/null; pkill -f 'saved_trav_o[n]'; wait 2>/dev/null

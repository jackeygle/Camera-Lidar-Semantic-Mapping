#!/bin/bash
# Headless test of the RViz views: Xvfb + software OpenGL, screenshots to outputs/dev/rviz/.
ROOT=/scratch/work/zhangx29/rellis_semantic_mapping; OUT=$ROOT/outputs/dev/rviz; mkdir -p $OUT
P=$ROOT/outputs/full/pipeline/00001
export APPTAINERENV_LIBGL_ALWAYS_SOFTWARE=1
apptainer exec --bind /scratch $ROOT/containers/ros_humble_viz.sif bash -c "
source /opt/ros/humble/setup.bash; source $ROOT/ros2_ws/install/setup.bash
export XDG_RUNTIME_DIR=/tmp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=\$((RANDOM % 100 + 1)) DISPLAY=:\$((RANDOM % 400 + 100))
Xvfb \$DISPLAY -screen 0 1400x900x24 +extension GLX &
XV=\$!; sleep 3
glxinfo 2>/dev/null | grep -E 'OpenGL (renderer|version)'
ros2 run rsm_ros map_viewer.py --ros-args -p prefix:=$P/d6_hold10 -p costmap:=$P/d6_hold10_costmap_recent.bin -p poses:=$ROOT/data/rellis/00001/poses.txt &
V=\$!; sleep 8
timeout 75 rviz2 -d $ROOT/ros2_ws/src/rsm_ros/rviz/saved_map.rviz > $OUT/rviz.log 2>&1 &
sleep 60
import -window root $OUT/saved_map.png
kill \$V \$XV; pkill -f map_viewer; wait 2>/dev/null
"
grep -iE "error|fatal|could not|failed" $OUT/rviz.log | head
ls -la $OUT

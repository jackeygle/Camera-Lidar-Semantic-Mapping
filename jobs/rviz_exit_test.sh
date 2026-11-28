#!/bin/bash
ROOT=/scratch/work/zhangx29/rellis_semantic_mapping; OUT=$ROOT/outputs/dev/rviz; P=$ROOT/outputs/full/pipeline/00001
timeout 110 apptainer exec --bind /scratch $ROOT/containers/ros_humble_viz.sif bash -c "
source /opt/ros/humble/setup.bash; source $ROOT/ros2_ws/install/setup.bash
export XDG_RUNTIME_DIR=\$(mktemp -d) ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=\$((RANDOM % 100 + 1)) LIBGL_ALWAYS_SOFTWARE=1 DISPLAY=:\$((RANDOM % 400 + 100))
Xvfb \$DISPLAY -screen 0 1400x900x24 +extension GLX > /dev/null 2>&1 & XV=\$!; sleep 3
ros2 run rsm_ros map_viewer.py --ros-args -p prefix:=$P/d6_hold10 -p costmap:=$P/d6_hold10_costmap_recent.bin -p poses:=$ROOT/data/rellis/00001/poses.txt & V=\$!; sleep 8
rviz2 -d $OUT/saved_cells.rviz > $OUT/exit.log 2>&1 & R=\$!
sleep 60; echo \"before kill: corrupted lines = \$(grep -c corrupted $OUT/exit.log), alive = \$(kill -0 \$R && echo yes)\"
kill -INT \$R; sleep 4; echo \"after kill: corrupted lines = \$(grep -c corrupted $OUT/exit.log)\"; kill \$V \$XV
"

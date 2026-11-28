#!/bin/bash
ROOT=/scratch/work/zhangx29/rellis_semantic_mapping; OUT=$ROOT/outputs/dev/rviz; P=$ROOT/outputs/full/pipeline/00001
timeout 230 apptainer exec --bind /scratch $ROOT/containers/ros_humble_viz.sif bash -c "
source /opt/ros/humble/setup.bash; source $ROOT/ros2_ws/install/setup.bash
export XDG_RUNTIME_DIR=\$(mktemp -d) ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=\$((RANDOM % 100 + 1)) LIBGL_ALWAYS_SOFTWARE=1 DISPLAY=:\$((RANDOM % 400 + 100))
Xvfb \$DISPLAY -screen 0 1400x900x24 +extension GLX > /dev/null 2>&1 & XV=\$!; sleep 3
ros2 run rsm_ros map_viewer.py --ros-args -p prefix:=$P/d6_hold10 -p costmap:=$P/d6_hold10_costmap_recent.bin -p poses:=$ROOT/data/rellis/00001/poses.txt & V=\$!; sleep 8
rviz2 -d $OUT/saved_cells.rviz > $OUT/saved_cells.log 2>&1 & R=\$!
sleep 50; import -window root $OUT/saved_cells.png; kill -0 \$R && echo SAVED_RVIZ_ALIVE; kill \$R \$V; pkill -f 'lib/rsm_ros/map_viewe[r]'; sleep 2
ros2 launch rsm_ros rellis_demo.launch.py seq_dir:=$ROOT/data/rellis/00001 last:=120 rate:=1.0 sky_free:=1 beam_dirs_path:=$ROOT/data/rellis/ouster_beam_dirs.bin occlusion:=zbuffer point_label_dir:=os1_cloud_node_salsanext lidar_store:=separate water_dark:=0.002 dynamic_hold:=10 publish_every:=5 costmap_every:=20 > $OUT/live_cells_node.log 2>&1 & L=\$!
sleep 4; rviz2 -d $OUT/live_cells.rviz > $OUT/live_cells.log 2>&1 & R=\$!
sleep 120; import -window root $OUT/live_cells.png; kill -0 \$R && echo LIVE_RVIZ_ALIVE
kill \$R \$L \$XV
"
grep -hciE "GLSL|active samplers|corrupted" $OUT/saved_cells.log $OUT/live_cells.log

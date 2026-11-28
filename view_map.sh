#!/bin/bash
# Show the semantic map in RViz. Run in a terminal of an Open OnDemand "Triton Desktop" session.
#   bash view_map.sh saved [seq]          finished map of a sequence (00000 00001 00003 00004), opens at once
#   bash view_map.sh live  [seq] [frames] map being built while the sequence replays (default 00001, 300 frames)
#   bash view_map.sh fpv   [seq] [frames] the same, seen from the vehicle: first-person 3D view, map overlaid on the camera
# RSM_GPU=1 (live, fpv; needs a desktop on a GPU node): occupancy on the GPU with the NDT model (keeps thin obstacles,
#   ~200 ms per scan on a V100), replay at 5 frames per second. RSM_OCC=occupancy: plain occupancy instead (~95 ms).
# Close the RViz window to stop. RSM_SHOT=file.png: no display needed, render off-screen and save a screenshot.
MODE=${1:-saved}; SEQ=${2:-00001}; LAST=${3:-300}
ROOT=/scratch/work/zhangx29/rellis_semantic_mapping
P=$ROOT/outputs/full/pipeline/$SEQ
case $MODE in saved|live|fpv) ;; *) echo "usage: bash view_map.sh saved|live|fpv [seq] [frames]"; exit 1 ;; esac
RUN=
for r in d6_hold10 w_camlidsep; do [ -f $P/${r}_semantic.bin ] && { RUN=$r; break; }; done
[ "$MODE" != saved ] || [ -n "$RUN" ] || { echo "no finished map for $SEQ under $P"; exit 1; }
# camera labels of the live view: the winter B2 student (S_b2_wf) where they exist, else the human ones
LABELS=pylon_camera_node_label_s_b2_wf; [ -d $ROOT/data/rellis/$SEQ/$LABELS ] || LABELS=pylon_camera_node_label_id
COST=; for c in ${RUN}_costmap_recent ${RUN}_costmap_v2 ${RUN}_costmap; do [ -f $P/$c.bin ] && { COST=$P/$c.bin; break; }; done
SIF=ros_humble_viz.sif; NV=; WS=install; RATE=1.0; GPU=false; OCC=occupancy
if [ -n "$RSM_GPU" ]; then SIF=ros_humble_seg.sif; NV=--nv; WS=install_gpu; RATE=5.0; GPU=true; OCC=${RSM_OCC:-ndt}; fi
exec apptainer exec $NV --bind /scratch $ROOT/containers/$SIF bash -c "
source /opt/ros/humble/setup.bash; source $ROOT/ros2_ws/$WS/setup.bash
unset SESSION_MANAGER  # avoids a harmless Qt session warning in the desktop
export XDG_RUNTIME_DIR=\$(mktemp -d) ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=\$((RANDOM % 100 + 1)) LIBGL_ALWAYS_SOFTWARE=1
trap 'kill 0' EXIT
if [ -n '$RSM_SHOT' ]; then
  export DISPLAY=:\$((RANDOM % 400 + 100)); Xvfb \$DISPLAY -screen 0 1600x1000x24 +extension GLX & sleep 3
fi
if [ $MODE = saved ]; then
  ros2 run rsm_ros map_viewer.py --ros-args -p prefix:=$P/$RUN -p costmap:=$COST -p poses:=$ROOT/data/rellis/$SEQ/poses.txt &
  CFG=saved_map.rviz; sleep 6
else
  ros2 launch rsm_ros rellis_demo.launch.py seq_dir:=$ROOT/data/rellis/$SEQ last:=$LAST rate:=$RATE gpu:=$GPU sky_free:=1 \
    beam_dirs_path:=$ROOT/data/rellis/ouster_beam_dirs.bin occlusion:=zbuffer point_label_dir:=os1_cloud_node_salsanext \
    lidar_store:=separate water_dark:=0.002 dynamic_hold:=10 min_water_cells:=10 publish_every:=5 costmap_every:=20 \
    occupancy_model:=$OCC \
    label_dir:=$LABELS viz_image_dir:=pylon_camera_node 2>&1 | grep --line-buffered -E 'ERROR|error|cost maps published|scans [0-9]|occlusion' &
  CFG=semantic_map.rviz; [ $MODE = fpv ] && CFG=first_person.rviz; sleep 4
fi
if [ -n '$RSM_SHOT' ]; then
  rviz2 -d $ROOT/ros2_ws/src/rsm_ros/rviz/\$CFG > /dev/null 2>&1 &
  sleep ${RSM_SHOT_WAIT:-45}; import -window root '$RSM_SHOT'
else
  rviz2 -d $ROOT/ros2_ws/src/rsm_ros/rviz/\$CFG
fi
"

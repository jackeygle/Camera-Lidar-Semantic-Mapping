#!/bin/bash
# GPU NDT mapper in ROS: full launch log for 120 frames of 00001 (no RViz).
ROOT=/scratch/work/zhangx29/rellis_semantic_mapping
apptainer exec --nv --bind /scratch $ROOT/containers/ros_humble_seg.sif bash -c "
source /opt/ros/humble/setup.bash; source $ROOT/ros2_ws/install_gpu/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=\$((RANDOM % 100 + 1))
timeout 150 ros2 launch rsm_ros rellis_demo.launch.py seq_dir:=$ROOT/data/rellis/00001 last:=120 rate:=5.0 gpu:=true sky_free:=1 \
  beam_dirs_path:=$ROOT/data/rellis/ouster_beam_dirs.bin occlusion:=zbuffer point_label_dir:=os1_cloud_node_salsanext \
  lidar_store:=separate water_dark:=0.002 dynamic_hold:=10 min_water_cells:=10 publish_every:=5 costmap_every:=20 \
  occupancy_model:=ndt label_dir:=pylon_camera_node_label_s_b2_wf 2>&1 | grep -E 'semantic_mapper|ERROR|rror'
"

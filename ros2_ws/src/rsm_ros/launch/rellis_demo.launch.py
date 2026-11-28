"""Replay a RELLIS-3D sequence into the semantic mapper.

  ros2 launch rsm_ros rellis_demo.launch.py seq_dir:=/path/to/data/rellis/00000 rate:=2.0 \
      output_prefix:=/tmp/rsm_00000 rviz:=true
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    arg = LaunchConfiguration
    args = [
        DeclareLaunchArgument("seq_dir", description="RELLIS-3D sequence directory (data/rellis/<seq>)"),
        DeclareLaunchArgument("first", default_value="0"),
        DeclareLaunchArgument("last", default_value="-1"),
        DeclareLaunchArgument("rate", default_value="2.0", description="replayed frames per wall-clock second"),
        DeclareLaunchArgument("output_prefix", default_value=""),
        DeclareLaunchArgument("target", default_value="points"),
        DeclareLaunchArgument("occlusion", default_value="none"),
        DeclareLaunchArgument("sky_free", default_value="1"),
        DeclareLaunchArgument("beam_dirs_path", default_value="",
                              description="data/rellis/ouster_beam_dirs.bin, needed when sky_free != 0"),
        DeclareLaunchArgument("gpu", default_value="false"),
        DeclareLaunchArgument("local_radius", default_value="0.0"),
        DeclareLaunchArgument("label_latency", default_value="0.0", description="test: delay label images [s]"),
        DeclareLaunchArgument("label_stamp_jitter", default_value="0.0", description="test: label stamp noise [s]"),
        DeclareLaunchArgument("label_dir", default_value="pylon_camera_node_label_id"),
        DeclareLaunchArgument("viz_image_dir", default_value="", description="camera folder: image panels for RViz"),
        DeclareLaunchArgument("point_label_dir", default_value="",
                              description="replay precomputed lidar labels (e.g. os1_cloud_node_salsanext)"),
        DeclareLaunchArgument("lidar_weight", default_value="0.25"),
        DeclareLaunchArgument("lidar_use_conf", default_value="true"),
        DeclareLaunchArgument("weighted_votes", default_value="true"),
        DeclareLaunchArgument("lidar_store", default_value="joint", description="joint | separate (camera priority)"),
        DeclareLaunchArgument("water_dark", default_value="0.0", description="dark intensity, 0 = no water statistics"),
        DeclareLaunchArgument("dynamic_hold", default_value="0", description="scans; 0 = moving objects not tracked"),
        DeclareLaunchArgument("min_water_cells", default_value="0", description="drop smaller water regions"),
        DeclareLaunchArgument("occupancy_model", default_value="occupancy",
                              description="occupancy | ndt (NDT-OM: keeps thin obstacles; use with gpu:=true)"),
        DeclareLaunchArgument("publish_every", default_value="20", description="scans between /semantic_voxels"),
        DeclareLaunchArgument("zb_cell", default_value="32"),
        DeclareLaunchArgument("zb_tol_rel", default_value="0.1"),
        DeclareLaunchArgument("costmap_every", default_value="10", description="scans between cost maps (0 = off)"),
        DeclareLaunchArgument("costmap_half_size", default_value="20.0"),
        DeclareLaunchArgument("vehicle_height", default_value="1.5"),
        DeclareLaunchArgument("rviz", default_value="false"),
    ]
    player = Node(package="rsm_ros", executable="rellis_player.py", name="rellis_player", output="screen",
                  parameters=[{"seq_dir": arg("seq_dir"), "first": arg("first"), "last": arg("last"),
                               "rate": arg("rate"), "label_latency": arg("label_latency"),
                               "label_stamp_jitter": arg("label_stamp_jitter"),
                               "point_label_dir": arg("point_label_dir"), "label_dir": arg("label_dir"),
                               "viz_image_dir": arg("viz_image_dir")}],
                  remappings=[("points", "/os1_cloud_node/points"), ("labels", "/pylon_camera_node/label_id"),
                              ("camera_info", "/pylon_camera_node/camera_info"), ("done", "/rellis_player/done")])
    mapper = Node(package="rsm_ros", executable="semantic_mapper_node", name="semantic_mapper", output="screen",
                  parameters=[{"target": arg("target"), "occlusion": arg("occlusion"), "sky_free": arg("sky_free"),
                               "beam_dirs_path": arg("beam_dirs_path"), "output_prefix": arg("output_prefix"),
                               "gpu": arg("gpu"), "local_radius": arg("local_radius"), "exit_on_done": True,
                               "lidar_weight": arg("lidar_weight"), "lidar_use_conf": arg("lidar_use_conf"),
                               "weighted_votes": arg("weighted_votes"), "zb_cell": arg("zb_cell"),
                               "zb_tol_rel": arg("zb_tol_rel"), "costmap_every": arg("costmap_every"),
                               "costmap_half_size": arg("costmap_half_size"),
                               "vehicle_height": arg("vehicle_height"), "lidar_store": arg("lidar_store"),
                               "water_dark": arg("water_dark"), "dynamic_hold": arg("dynamic_hold"),
                               "min_water_cells": arg("min_water_cells"),
                               "occupancy_model": arg("occupancy_model"),
                               "publish_every": arg("publish_every")}],
                  remappings=[("points", "/os1_cloud_node/points"), ("labels", "/pylon_camera_node/label_id"),
                              ("camera_info", "/pylon_camera_node/camera_info"), ("done", "/rellis_player/done")])
    rviz = Node(package="rviz2", executable="rviz2", name="rviz", condition=IfCondition(arg("rviz")),
                arguments=["-d", PathJoinSubstitution([FindPackageShare("rsm_ros"), "rviz", "semantic_map.rviz"])])
    return LaunchDescription(args + [player, mapper, rviz])

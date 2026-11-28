"""Full online pipeline on a RELLIS-3D replay: camera image + raw scan -> segmentation_node (SegFormer student) and
lidar_segmentation_node (SalsaNext) -> semantic_mapper_node. Nothing precomputed except the replayed sensors and poses.

  ros2 launch rsm_ros rellis_live.launch.py root:=/path/rellis_semantic_mapping seq:=00001 last:=300 rate:=1.5 \
      output_prefix:=/path/run
Needs containers/ros_humble_seg.sif with --nv.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    arg = LaunchConfiguration
    root = arg("root")
    args = [DeclareLaunchArgument("root", description="rellis_semantic_mapping directory"),
            DeclareLaunchArgument("seq", default_value="00001"), DeclareLaunchArgument("first", default_value="0"),
            DeclareLaunchArgument("last", default_value="-1"), DeclareLaunchArgument("rate", default_value="1.5"),
            DeclareLaunchArgument("output_prefix", default_value=""),
            DeclareLaunchArgument("student", default_value="b2", description="b1 | b2: data/models/student_<student>"),
            DeclareLaunchArgument("weights", description="runs/S_b2_wf/final.pt"),
            DeclareLaunchArgument("queue", default_value="1000", description="image queue: large = drop nothing"),
            DeclareLaunchArgument("water_dark", default_value="0.002"),
            DeclareLaunchArgument("rviz", default_value="false")]
    remap = [("labels", "/pylon_camera_node/label_id"), ("camera_info", "/pylon_camera_node/camera_info"),
             ("done", "/rellis_player/done")]
    player = Node(package="rsm_ros", executable="rellis_player.py", name="rellis_player", output="screen",
                  parameters=[{"seq_dir": [root, "/data/rellis/", arg("seq")], "first": arg("first"),
                               "last": arg("last"), "rate": arg("rate"), "label_dir": "",
                               "image_dir": "pylon_camera_node"}],
                  remappings=remap + [("points", "/os1_cloud_node/points"), ("image", "/pylon_camera_node/image")])
    seg = Node(package="rsm_ros", executable="segmentation_node.py", name="segmentation", output="screen",
               parameters=[{"config_dir": [root, "/data/models/student_", arg("student")],
                            "weights": arg("weights"), "queue": arg("queue")}],
               remappings=[("image", "/pylon_camera_node/image"), ("labels", "/pylon_camera_node/label_id")])
    lidar_seg = Node(package="rsm_ros", executable="lidar_segmentation_node.py", name="lidar_segmentation",
                     output="screen", parameters=[{"rsm_scripts_dir": [root, "/scripts"]}],
                     remappings=[("points", "/os1_cloud_node/points"), ("labelled_points", "/os1_cloud_node/labelled")])
    mapper = Node(package="rsm_ros", executable="semantic_mapper_node", name="semantic_mapper", output="screen",
                  parameters=[{"occlusion": "zbuffer", "zb_cell": 32, "zb_tol_rel": 0.1, "sky_free": 1,
                               "beam_dirs_path": [root, "/data/rellis/ouster_beam_dirs.bin"],
                               "output_prefix": arg("output_prefix"), "exit_on_done": True, "lidar_use_conf": True,
                               "lidar_store": "separate", "water_dark": arg("water_dark"), "dynamic_hold": 10,
                               "min_water_cells": 10,
                               "costmap_every": 10, "publish_every": 5}],
                  remappings=remap + [("points", "/os1_cloud_node/labelled")])
    rviz = Node(package="rviz2", executable="rviz2", name="rviz", condition=IfCondition(arg("rviz")),
                arguments=["-d", PathJoinSubstitution([FindPackageShare("rsm_ros"), "rviz", "semantic_map.rviz"])])
    # the segmentation nodes wait for data for ever: end everything when the mapper has saved the map
    stop = RegisterEventHandler(OnProcessExit(target_action=mapper, on_exit=[EmitEvent(event=Shutdown())]))
    return LaunchDescription(args + [player, seg, lidar_seg, mapper, rviz, stop])

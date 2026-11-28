cmake_minimum_required(VERSION 3.16)
project(rsm_ros CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
# RSM_WITH_GPU: use the CUDA build of ohm (GpuMap occupancy, node parameter gpu:=true).
option(RSM_WITH_GPU "Build with ohm GPU (CUDA) occupancy support" OFF)
if(RSM_WITH_GPU)
  find_package(ohm CONFIG REQUIRED COMPONENTS CUDA)
else()
  find_package(ohm CONFIG REQUIRED)
endif()
find_package(PNG REQUIRED)

# The mapping algorithm is shared with the offline tools in <repo>/src (semantic_mapper.h and friends).
set(RSM_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../src" CACHE PATH "rellis_semantic_mapping/src")

add_executable(semantic_mapper_node src/semantic_mapper_node.cpp)
target_include_directories(semantic_mapper_node PRIVATE ${RSM_CORE_DIR})
target_link_libraries(semantic_mapper_node ohm::ohm PNG::PNG)
if(RSM_WITH_GPU)
  target_compile_definitions(semantic_mapper_node PRIVATE RSM_WITH_GPU)
  target_link_libraries(semantic_mapper_node ${OHM_GPU_LIBRARY})
endif()
ament_target_dependencies(semantic_mapper_node rclcpp sensor_msgs std_msgs geometry_msgs nav_msgs tf2 tf2_ros)

install(TARGETS semantic_mapper_node DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/rellis_player.py scripts/segmentation_node.py scripts/lidar_segmentation_node.py scripts/map_viewer.py scripts/pose_to_tf.py
        scripts/hello_talker.py scripts/hello_listener.py scripts/cloud_filter.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch rviz DESTINATION share/${PROJECT_NAME})

ament_package()

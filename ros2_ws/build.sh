#!/bin/bash
# Build the ROS 2 workspace (ohm + rsm_ros) inside the container:
#   apptainer exec --bind /scratch containers/ros_humble_dev.sif bash ros2_ws/build.sh
set -e
source /opt/ros/humble/setup.bash
cd "$(dirname "$0")"
colcon build --symlink-install --event-handlers console_direct- \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DOHM_FEATURE_CUDA=OFF -DOHM_FEATURE_OPENCL=OFF \
  -DOHM_FEATURE_HEIGHTMAP_IMAGE=OFF -DOHM_FEATURE_PDAL=OFF -DOHM_FEATURE_TEST=OFF -DOHM_FEATURE_EIGEN=ON \
  -DOHM_FEATURE_THREADS=ON -DCMAKE_CUDA_COMPILER=NOTFOUND \
  "-DCMAKE_CXX_FLAGS=-include utility -include cstdint -include limits -include stdexcept"

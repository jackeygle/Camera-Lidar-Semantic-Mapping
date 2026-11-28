#!/bin/bash
# GPU (CUDA) build of the ROS workspace into build_gpu/ and install_gpu/, next to the CPU build. nvcc comes from the
# cluster's CUDA toolkit, bound into the container:
#   apptainer exec --nv --bind /scratch,/appl containers/ros_humble_seg.sif bash ros2_ws/build_gpu.sh <CUDA_HOME>
set -e
CUDA=$1
source /opt/ros/humble/setup.bash
cd "$(dirname "$0")"
export PATH=$CUDA/bin:$PATH CUDA_HOME=$CUDA CUDA_BIN_PATH=$CUDA LD_LIBRARY_PATH=$CUDA/lib:$CUDA/lib64:$LD_LIBRARY_PATH
nvcc --version | head -1
colcon build --build-base build_gpu --install-base install_gpu --symlink-install --event-handlers console_direct- \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DOHM_FEATURE_CUDA=ON -DOHM_FEATURE_OPENCL=OFF -DRSM_WITH_GPU=ON \
  "-DOHM_CUDA_ARCHITECTURES=70;80;90" -DCUDA_TOOLKIT_ROOT_DIR=$CUDA \
  -DOHM_FEATURE_HEIGHTMAP_IMAGE=OFF -DOHM_FEATURE_PDAL=OFF -DOHM_FEATURE_TEST=OFF -DOHM_FEATURE_EIGEN=ON \
  -DOHM_FEATURE_THREADS=ON \
  "-DCMAKE_CXX_FLAGS=-include utility -include cstdint -include limits -include stdexcept"

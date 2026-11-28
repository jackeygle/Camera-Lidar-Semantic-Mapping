#!/bin/bash
# Build ohm with CUDA into install_cuda/ (separate from the CPU build in install/).
set -e
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
module load cuda/12.6.2
P=$RSM_ROOT
cmake -S $P/third_party/ohm -B $P/build/ohm_cuda -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$P/install_cuda \
  -DOHM_FEATURE_CUDA=ON -DOHM_FEATURE_OPENCL=OFF -DOHM_CUDA_ARCHITECTURES="70;80;90" \
  -DOHM_FEATURE_HEIGHTMAP=ON -DOHM_FEATURE_HEIGHTMAP_IMAGE=OFF -DOHM_FEATURE_EIGEN=ON -DOHM_FEATURE_THREADS=ON \
  -DOHM_FEATURE_PDAL=OFF -DOHM_FEATURE_TEST=OFF -Dglm_DIR=$P/cmake/glm-shim -Wno-dev \
  "-DCMAKE_CXX_FLAGS=-include utility -include cstdint -include limits -include stdexcept"
cmake --build $P/build/ohm_cuda -j 16
cmake --install $P/build/ohm_cuda

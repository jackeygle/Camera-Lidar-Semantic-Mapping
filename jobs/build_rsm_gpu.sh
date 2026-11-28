#!/bin/bash
# Build the tools in src/ against the CUDA ohm (install_cuda) into build/rsm_gpu.
set -e
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
module load cuda/12.6.2
cmake -S $RSM_ROOT/src -B $RSM_ROOT/build/rsm_gpu -DRSM_WITH_GPU=ON -DCMAKE_PREFIX_PATH=$RSM_ROOT/install_cuda -Wno-dev
cmake --build $RSM_ROOT/build/rsm_gpu -j 8 --target build_semantic_map

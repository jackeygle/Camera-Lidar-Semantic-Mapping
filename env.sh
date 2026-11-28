# Usage: source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
# Loads Triton modules for Python data work and for building against ohm (C++). The C++ toolchain is loaded last so
# its gcc/cmake come before the ones bundled with the PyTorch environment on PATH.
source /etc/profile
module load scicomp-pytorch-env/2026.1
module load triton/2025.1-gcc gcc/13.3.0 cmake/3.30.5 glm/1.0.1 eigen/3.4.0 intel-tbb/2021.12.0 zlib/1.3.1 libpng/1.6.39

export RSM_ROOT=/scratch/work/zhangx29/rellis_semantic_mapping
export RSM_DATA=$RSM_ROOT/data/rellis
export CMAKE_PREFIX_PATH=$RSM_ROOT/install:$CMAKE_PREFIX_PATH
export PATH=$RSM_ROOT/install/bin:$PATH

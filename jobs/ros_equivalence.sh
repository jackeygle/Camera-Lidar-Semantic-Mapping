#!/bin/bash
# ROS 2 replay vs offline tool on the same frames (run on a compute node):
#   srun -p interactive -c 4 --mem=12G --time=00:20:00 bash jobs/ros_equivalence.sh [seq] [last]
SEQ=${1:-00000}
LAST=${2:-199}
EXTRA=${3:-}
TAG=${4:-ros}
cd /scratch/work/zhangx29/rellis_semantic_mapping
apptainer exec --bind /scratch containers/ros_humble_dev.sif bash ros2_ws/test_equivalence.sh $SEQ $LAST "$EXTRA" $TAG
source env.sh >/dev/null 2>&1
build/rsm/build_semantic_map $RSM_DATA/$SEQ outputs/dev/ros/cli_${SEQ}_$LAST --last $LAST --target points \
  --occlusion none --sky-free 1 | tail -1
# Poses pass through TF as quaternions, so a few points on voxel borders may land in the neighbour voxel.
cd scripts && OMP_NUM_THREADS=1 python3 -c "
import numpy as np; from evaluate_semantic import REC
a = np.fromfile('../outputs/dev/ros/${TAG}_${SEQ}_${LAST}_semantic.bin', dtype=REC)
b = np.fromfile('../outputs/dev/ros/cli_${SEQ}_${LAST}_semantic.bin', dtype=REC)
print('records', len(a), len(b), '; positions identical', len(a) == len(b) and np.array_equal(a['xyz'], b['xyz']))
if len(a) == len(b):
    print('voxels with a different class count', int((a['count'] != b['count']).any(1).sum()),
          '; different MAP label', int((a['count'].argmax(1) != b['count'].argmax(1)).sum()),
          '; occupied/free flips', int(((a['p_occ'] >= 0.5) != (b['p_occ'] >= 0.5)).sum()))
"

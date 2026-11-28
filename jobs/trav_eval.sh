#!/bin/bash
# Traversability comparison for one sequence: camera-only vs camera+lidar semantics, moving classes removed,
# against the GT-class reference built on the same map.
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export OMP_NUM_THREADS=1
S=$1; VH=${2:-1.5}
cd $RSM_ROOT/scripts
P=$RSM_ROOT/outputs/full/pipeline/$S; T=$RSM_ROOT/outputs/full/traversability; mkdir -p $T
for run in c_cam_zb32 c_camlid_zb32; do
  python3 analyse_geometry.py $P/$run $T/${S}_${run}_dyn --seq $S --dynamic person,vehicle 2>&1 | grep removed
done
python3 analyse_geometry.py $P/c_cam_zb32 $T/${S}_gtsem_dyn --seq $S --sem-source gt --dynamic person,vehicle 2>&1 | grep removed
for run in c_cam_zb32 c_camlid_zb32; do
  echo "== $S $run"
  python3 traversability.py $T/${S}_${run}_dyn $T/${S}_gtsem_dyn $T/${S}_${run}_trav --seq $S --vehicle-height $VH 2>&1 \
    | grep -v "Warn\|generic_filter"
done

#!/bin/bash
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh; export OMP_NUM_THREADS=1
cd $RSM_ROOT/scripts; P=$RSM_ROOT/outputs/full/pipeline; O=$RSM_ROOT/outputs/full/consistency
for job in "00000 c_cam_zb32" "00000 c_camlid_zb32" "00001 c_cam_zb32" "00001 c_camlid_zb32"; do
  set -- $job
  python3 consistency_check.py $1 $P/$1/$2 $P/$1/${2}_geometry $O/cons_$1_$2.json
done

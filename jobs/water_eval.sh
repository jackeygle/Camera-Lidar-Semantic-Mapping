#!/bin/bash
# usage: water_eval.sh TAG [extra water_cues args]
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh; export OMP_NUM_THREADS=1
cd $RSM_ROOT/scripts; P=$RSM_ROOT/outputs/full/pipeline; O=$RSM_ROOT/outputs/full/water
tag=$1; shift; extra=("$@")
for job in "00000 full_sky1" "00004 full_sky1" "00003 full_sky1" "00001 c_cam_zb32"; do
  set -- $job
  [ -f $P/$1/${2}_geometry.npz ] || { echo "skip $1 $2"; continue; }
  echo "######## $1 $2"
  python3 water_cues.py $1 $P/$1/${2}_geometry $O/water_${tag}_$1_$2.json "${extra[@]}" 2>&1 | grep -v "Warn\|warn\|nanmean"
done

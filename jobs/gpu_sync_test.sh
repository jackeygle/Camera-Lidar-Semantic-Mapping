#!/bin/bash
# Timing: GPU NDT with full-layer sync vs occupancy-only sync, plus plain GPU occupancy; 00001 frames 0-800.
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
module load cuda/12.6.2 2>/dev/null
B=$RSM_ROOT/bin; O=$RSM_ROOT/outputs/dev/gpu_sync
OPTS="--target points --occlusion zbuffer --zb-cell 32 --zb-tol-abs 0.5 --zb-tol-rel 0.1 --sky-free 1 --lidar-labels os1_cloud_node_salsanext --lidar-conf 1 --lidar-store separate --water-dark 0.002 --dynamic-hold 10 --gpu 1 --first 0 --last 800"
nvidia-smi --query-gpu=name --format=csv,noheader
for run in "nodyn $B/build_semantic_map_gpu_20261117c --occupancy-model ndt --dynamic-hold 0" \
           "occsync $B/build_semantic_map_gpu_20261117b --occupancy-model ndt" \
           "lazydyn $B/build_semantic_map_gpu_20261117c --occupancy-model ndt" \
           "plain $B/build_semantic_map_gpu_20261117c"; do
  set -- $run; name=$1; bin=$2; shift 2
  echo "== $name"
  $bin $RSM_DATA/00001 $O/$name $OPTS "$@" | grep -E "done in|time per scan"
done

#!/bin/bash
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
O=$RSM_ROOT/outputs/dev/ndt; mkdir -p $O
OPT="--target points --occlusion zbuffer --zb-cell 32 --zb-tol-abs 0.5 --zb-tol-rel 0.1 --sky-free 1 --lidar-labels os1_cloud_node_salsanext --lidar-conf 1 --lidar-store separate --dynamic-hold 10 --last 149"
for m in occupancy ndt; do
  echo "== $m"; $RSM_ROOT/build/rsm/build_semantic_map $RSM_DATA/00001 $O/$m $OPT --occupancy-model $m 2>&1 | tail -2 | cut -c1-200
done

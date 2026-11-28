#!/bin/bash
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
O=$RSM_ROOT/outputs/dev/dynamic; mkdir -p $O
OPT="--target points --occlusion zbuffer --zb-cell 32 --zb-tol-abs 0.5 --zb-tol-rel 0.1 --sky-free 1 --lidar-labels os1_cloud_node_salsanext --lidar-conf 1 --lidar-store separate --first 0 --last 400 --check-dynamic 1"
$RSM_ROOT/build/rsm/build_semantic_map $RSM_DATA/00001 $O/nohold $OPT | tail -3
$RSM_ROOT/build/rsm/build_semantic_map $RSM_DATA/00001 $O/hold10 $OPT --dynamic-hold 10 | tail -3
grep dynamic_cleared $O/*_stats.txt

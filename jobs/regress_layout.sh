#!/bin/bash
# Regression: new 48-byte layer with default options == frozen binary; then smoke-test separate storage + water stats.
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
O=$RSM_ROOT/outputs/dev/layout48; mkdir -p $O
OPT="--target points --occlusion zbuffer --zb-cell 32 --zb-tol-abs 0.5 --zb-tol-rel 0.1 --sky-free 1 --lidar-labels os1_cloud_node_salsanext --lidar-conf 1 --first 0 --last 300"
$RSM_ROOT/bin/build_semantic_map_20261025_1426 $RSM_DATA/00001 $O/old $OPT | tail -2
$RSM_ROOT/build/rsm/build_semantic_map $RSM_DATA/00001 $O/new $OPT | tail -2
cmp $O/old_semantic.bin $O/new_semantic.bin && echo IDENTICAL

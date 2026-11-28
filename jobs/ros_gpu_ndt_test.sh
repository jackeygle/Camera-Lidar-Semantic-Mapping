#!/bin/bash
# Headless check of view_map.sh live/fpv in GPU mode (NDT): mapper output + screenshots in outputs/dev/rviz/.
ROOT=/scratch/work/zhangx29/rellis_semantic_mapping; OUT=$ROOT/outputs/dev/rviz; mkdir -p $OUT
nvidia-smi --query-gpu=name --format=csv,noheader
cd $ROOT
RSM_GPU=1 RSM_SHOT=$OUT/gpu_ndt_live.png RSM_SHOT_WAIT=90 timeout 240 bash view_map.sh live 00001 400
echo "exit $?"
RSM_GPU=1 RSM_SHOT=$OUT/gpu_ndt_fpv.png RSM_SHOT_WAIT=60 timeout 200 bash view_map.sh fpv 00001 300
echo "exit $?"
ls -la $OUT/gpu_ndt_*.png

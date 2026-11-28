#!/bin/bash
# CPU vs GPU occupancy timing on one node (frames 0..LAST of seq 00000).
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
module load cuda/12.6.2
LAST=${1:-499}
O=$RSM_ROOT/outputs/dev/bench; mkdir -p $O
nvidia-smi --query-gpu=name --format=csv,noheader; lscpu | grep "Model name"
run() { echo "== $1"; shift; "$@" | grep -E "time per scan|done in"; }
for sky in 0 1; do
  run "CPU points none sky$sky" $RSM_ROOT/build/rsm/build_semantic_map $RSM_DATA/00000 $O/cpu_pt_sky$sky --last $LAST --sky-free $sky
  run "GPU points none sky$sky" $RSM_ROOT/build/rsm_gpu/build_semantic_map $RSM_DATA/00000 $O/gpu_pt_sky$sky --last $LAST --sky-free $sky --gpu 1
done
run "GPU points zbuffer32 sky1" $RSM_ROOT/build/rsm_gpu/build_semantic_map $RSM_DATA/00000 $O/gpu_zb_sky1 --last $LAST --sky-free 1 --gpu 1 --occlusion zbuffer --zb-cell 32 --zb-tol-rel 0.1
run "GPU pixels raycast-depth sky1" $RSM_ROOT/build/rsm_gpu/build_semantic_map $RSM_DATA/00000 $O/gpu_px_sky1 --last $LAST --sky-free 1 --gpu 1 --target pixels --occlusion raycast-depth --zb-tol-rel 0.1

#!/bin/bash
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export PYTHONPATH=$RSM_ROOT/pydeps HF_HOME=/scratch/work/zhangx29/home_offload/.cache/huggingface
cd $RSM_ROOT/scripts
nvidia-smi --query-gpu=name --format=csv,noheader
rm -rf $RSM_ROOT/runs/smoke_kd
python3 train_seg.py --name smoke_kd --kind segformer_b1 --train rellis_train rugd_train --unlabelled rellis_unlab_train \
  --teachers dinov2:$RSM_ROOT/runs/T3_dino_RR/final.pt mask2former:$RSM_ROOT/runs/T2_m2f_RR/final.pt \
  --iters 100 --warmup 10 --workers 12 --ckpt-every 50 2>&1 | grep -E "images|iter 50 |iter 100 |done|Error|Traceback"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
python3 eval_seg.py --kind ensemble --ckpt dinov2:$RSM_ROOT/runs/T3_dino_RR/final.pt,mask2former:$RSM_ROOT/runs/T2_m2f_RR/final.pt \
  --lists goose_test --limit 40 2>&1 | grep -E "imgs|Error|Traceback"
python3 eval_seg.py --kind segformer_b1 --ckpt $RSM_ROOT/runs/smoke_kd/final.pt --lists goose_test --limit 40 2>&1 | grep -E "imgs|Error|Traceback"
rm -rf $RSM_ROOT/runs/smoke_kd

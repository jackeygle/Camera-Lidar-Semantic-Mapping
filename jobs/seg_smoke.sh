#!/bin/bash
# Smoke test: every model kind trains a few iterations and evaluates on a few images.
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export PYTHONPATH=$RSM_ROOT/pydeps HF_HOME=/scratch/work/zhangx29/home_offload/.cache/huggingface
cd $RSM_ROOT/scripts
python3 eval_seg.py --kind hrnet_rellis --limit 6 2>&1 | grep -E "imgs|Error|error"
for k in ${KINDS:-segformer mask2former dinov2 hrnet}; do
  rm -rf $RSM_ROOT/runs/smoke_$k
  python3 train_seg.py --name smoke_$k --kind $k --train rellis_train rugd_train --iters 200 --batch 16 --warmup 10 \
    --workers 12 --ckpt-every 20 2>&1 | grep -E "iter 100 |iter 200 |done|Error|error|Traceback" | head -5
  python3 eval_seg.py --kind $k --ckpt $RSM_ROOT/runs/smoke_$k/final.pt --limit 4 --lists rellis_val goose_test 2>&1 \
    | grep -E "imgs|Error|error|Traceback"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
done

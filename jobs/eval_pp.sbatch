#!/bin/bash
# Test-time preprocessing study: sbatch jobs/eval_pp.sbatch <out_tag> <kind> <ckpt|-> <limits: goose rugd rellis> <variants...>
#SBATCH --job-name=rsm-evalpp
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export PYTHONPATH=$RSM_ROOT/pydeps HF_HOME=/scratch/work/zhangx29/home_offload/.cache/huggingface
tag=$1; kind=$2; ck=$3; lg=$4; lu=$5; lr=$6; shift 6
cd $RSM_ROOT/scripts
for list in goose_test:$lg rugd_test:$lu rellis_test:$lr; do
  python3 eval_seg.py --kind $kind --ckpt $ck --lists ${list%%:*} --limit ${list##*:} --preprocess "$@" \
    --json $RSM_ROOT/outputs/full/teacher/pp_${tag}_${list%%:*}.json
done

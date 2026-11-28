#!/bin/bash
# Evaluate runs/<name>/final.pt (or the original HRNet with kind hrnet_rellis): sbatch jobs/eval_seg.sbatch <name> <kind>
#SBATCH --job-name=rsm-evalseg
#SBATCH --partition=gpu-v100-32g,gpu-a100-80g
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export PYTHONPATH=$RSM_ROOT/pydeps HF_HOME=/scratch/work/zhangx29/home_offload/.cache/huggingface
name=$1; kind=$2
mkdir -p $RSM_ROOT/outputs/full/teacher
cd $RSM_ROOT/scripts
if [ "$kind" = hrnet_rellis ]; then ck=""; else ck="--ckpt $RSM_ROOT/runs/$name/final.pt"; fi
python3 eval_seg.py --kind $kind $ck --lists rellis_val rellis_test rugd_val rugd_test goose_test \
  --json $RSM_ROOT/outputs/full/teacher/eval_$name.json

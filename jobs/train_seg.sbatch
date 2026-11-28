#!/bin/bash
# One 4 h training segment: sbatch jobs/train_seg.sbatch <name> <kind> <lr> <train lists...>
# Saves runs/<name>/last.pt before the limit; submit the same command again (dependency afterany) to resume.
#SBATCH --job-name=rsm-train
#SBATCH --partition=gpu-h200-141g-m,gpu-h200-141g-short,gpu-h100-80g
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export PYTHONPATH=$RSM_ROOT/pydeps HF_HOME=/scratch/work/zhangx29/home_offload/.cache/huggingface
name=$1; kind=$2; lr=$3; shift 3
cd $RSM_ROOT/scripts
python3 train_seg.py --name $name --kind $kind --lr $lr --train "$@" --max-minutes 220

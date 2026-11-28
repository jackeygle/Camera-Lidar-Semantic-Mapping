#!/bin/bash
# Resumable 4 h segment of a winter B2 student: sbatch jobs/train_winter.sbatch <name> <lists...>
#SBATCH --job-name=rsm-twin
#SBATCH --partition=gpu-a100-80g,gpu-h100-80g,gpu-h100-80g-short,gpu-h200-141g-short,gpu-h200-141g-m
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export PYTHONPATH=$RSM_ROOT/pydeps HF_HOME=/scratch/work/zhangx29/home_offload/.cache/huggingface
name=$1; shift
cd $RSM_ROOT/scripts
[ -f $RSM_ROOT/runs/$name/done ] || python3 train_seg.py --name $name --kind segformer_b2 --lr 6e-5 --train "$@" --max-minutes 220

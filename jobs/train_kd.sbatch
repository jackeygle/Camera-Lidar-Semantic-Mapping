#!/bin/bash
# One 4 h student training segment (resumable): sbatch jobs/train_kd.sbatch <name> <kind> [train_seg.py options...]
#SBATCH --job-name=rsm-student
#SBATCH --partition=gpu-h200-141g-m,gpu-h200-141g-short,gpu-h100-80g,gpu-a100-80g
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export PYTHONPATH=$RSM_ROOT/pydeps HF_HOME=/scratch/work/zhangx29/home_offload/.cache/huggingface
name=$1; kind=$2; shift 2
cd $RSM_ROOT/scripts
python3 train_seg.py --name $name --kind $kind --lr 6e-5 --train rellis_train rugd_train --max-minutes 220 "$@"

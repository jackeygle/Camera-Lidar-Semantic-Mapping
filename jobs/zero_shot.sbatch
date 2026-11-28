#!/bin/bash
# Zero-shot teacher candidates (ADE20K models) vs HRNet on 00001, 4 navigation groups.
#SBATCH --job-name=rsm-zeroshot
#SBATCH --partition=gpu-v100-32g,gpu-a100-80g
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export HF_HOME=/scratch/work/zhangx29/home_offload/.cache/huggingface
cd $RSM_ROOT/scripts
python3 zero_shot_teachers.py --every 5 --json $RSM_ROOT/outputs/full/analysis/zero_shot_teachers.json

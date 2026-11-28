#!/bin/bash
# HRNet+OCR segmentation of every camera image, one array task per sequence:
#   sbatch --array=0-4 jobs/segment.sbatch 00000 00001 00002 00003 00004
#SBATCH --job-name=rsm-seg
#SBATCH --partition=gpu-v100-32g,gpu-v100-16g
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%A_%a.out
set -e
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export PYTHONPATH=$RSM_ROOT/pydeps
args=("$@")
python3 $RSM_ROOT/scripts/segment_images.py ${args[$SLURM_ARRAY_TASK_ID]}

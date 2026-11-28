#!/bin/bash
# One line of a table "<seq> <first> <last> <kind> <ckpt> <tag>": label camera frames with a 9-class model.
#   sbatch --array=1-N jobs/segment_9cls.sbatch jobs/segment_9cls.txt
#SBATCH --job-name=rsm-seg9
#SBATCH --partition=gpu-v100-16g,gpu-v100-32g
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%A_%a.out
set -e
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
line=$(grep -v '^#' "$1" | grep -v '^\s*$' | sed -n "${SLURM_ARRAY_TASK_ID}p")
read -r seq first last kind ckpt tag <<< "$line"
cd $RSM_ROOT/scripts
python3 segment_images_9cls.py $seq --kind $kind --ckpt $RSM_ROOT/$ckpt --tag $tag --first $first --last $last

#!/bin/bash
#SBATCH --job-name=rsm-gdata
#SBATCH --partition=batch-milan,batch-csl
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
set -e
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
cd $RSM_ROOT/data/goose/raw
[ -s goose_2d_train.zip ] && unzip -tq goose_2d_train.zip > /dev/null 2>&1 || env -u LD_LIBRARY_PATH /usr/bin/curl -fsSL -C - --retry 5 -o goose_2d_train.zip https://goose-dataset.de/storage/goose_2d_train.zip
cd $RSM_ROOT/scripts
python3 prepare_goose_train.py
rm -f $RSM_ROOT/data/goose/raw/goose_2d_train.zip

#!/bin/bash
#SBATCH --job-name=rsm-gexd
#SBATCH --partition=batch-milan,batch-csl
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
set -e
cd /scratch/work/zhangx29/rellis_semantic_mapping/data/goose_ex/raw
/usr/bin/curl -fsSL -C - --retry 5 -o gooseEx_2d_train.zip https://goose-dataset.de/storage/gooseEx_2d_train.zip
/usr/bin/curl -fsSL -C - --retry 5 -o gooseEx_2d_val.zip https://goose-dataset.de/storage/gooseEx_2d_val.zip
unzip -Z1 gooseEx_2d_train.zip > train_files.txt
unzip -Z1 gooseEx_2d_val.zip > val_files.txt
wc -l train_files.txt val_files.txt

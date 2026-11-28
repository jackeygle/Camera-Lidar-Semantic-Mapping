#!/bin/bash
#SBATCH --job-name=rsm-wds
#SBATCH --partition=batch-milan,batch-csl
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
set -e
cd /scratch/work/zhangx29/rellis_semantic_mapping/data/waterdataset/raw
/usr/bin/curl -fsSL -C - --retry 5 -o water_v2.zip https://www.ece.lsu.edu/xinli/WaterNet/Data/water_v2.zip
unzip -Z1 water_v2.zip > files.txt
wc -l files.txt

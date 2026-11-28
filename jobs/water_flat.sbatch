#!/bin/bash
# Raw lidar height statistics per ground cell: sbatch --array=0-3 jobs/water_flat.sbatch
#SBATCH --job-name=rsm-wflat
#SBATCH --partition=batch-milan,batch-csl,batch-skl
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%A_%a.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export OMP_NUM_THREADS=1
seqs=(00000 00001 00003 00004); s=${seqs[$SLURM_ARRAY_TASK_ID]}
P=$RSM_ROOT/outputs/full/pipeline/$s; O=$RSM_ROOT/outputs/full/water; cd $RSM_ROOT/scripts
python3 water_flat.py stats $s $P/w_cam_costmap_v2.bin $O/flat_$s.npz

#!/bin/bash
#SBATCH --job-name=rsm-wve2
#SBATCH --partition=batch-milan,batch-csl,batch-skl
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export OMP_NUM_THREADS=1
P=$RSM_ROOT/outputs/full/pipeline; O=$RSM_ROOT/outputs/full/water; cd $RSM_ROOT/scripts
python3 water_views.py eval $O/views_eval.json \
  00000 $P/00000/w_cam_costmap_v2.bin $O/views_00000.npz $P/00000/w_b2_costmap.bin , \
  00001 $P/00001/w_cam_costmap_v2.bin $O/views_00001.npz $P/00001/w_b2_costmap.bin , \
  00002 $P/00002/w_b2_costmap.bin $O/views_00002.npz $P/00002/w_b2_costmap.bin , \
  00003 $P/00003/w_cam_costmap_v2.bin $O/views_00003.npz , \
  00004 $P/00004/w_cam_costmap_v2.bin $O/views_00004.npz

#!/bin/bash
# Per-cell multi-view appearance statistics: sbatch --array=0-4 jobs/water_views.sbatch
#SBATCH --job-name=rsm-wview
#SBATCH --partition=batch-milan,batch-csl,batch-skl
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%A_%a.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export OMP_NUM_THREADS=2
P=$RSM_ROOT/outputs/full/pipeline; O=$RSM_ROOT/outputs/full/water; cd $RSM_ROOT/scripts
case $SLURM_ARRAY_TASK_ID in
  0) a="00000 $P/00000/w_cam_costmap_v2.bin $O/flat_00000.npz 0 99999" ;;
  1) a="00001 $P/00001/w_cam_costmap_v2.bin $O/flat_00001.npz 0 99999" ;;
  2) a="00003 $P/00003/w_cam_costmap_v2.bin $O/flat_00003.npz 0 99999" ;;
  3) a="00004 $P/00004/w_cam_costmap_v2.bin $O/flat_00004.npz 0 99999" ;;
  4) a="00002 $P/00002/w_b2_costmap.bin - 2158 4146" ;;
esac
set -- $a
python3 water_views.py stats $1 $2 $3 $4 $5 $O/views_$1.npz

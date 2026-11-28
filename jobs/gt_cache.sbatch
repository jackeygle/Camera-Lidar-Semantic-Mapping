#!/bin/bash
# Build GT voxel caches (outputs/gt_cache) for the sequences given as arguments, one array task each.
#   sbatch --array=0-3 jobs/gt_cache.sbatch 00001 00002 00003 00004
#SBATCH --job-name=rsm-gt
#SBATCH --partition=batch-milan,batch-csl,batch-skl
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%A_%a.out
set -e
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
args=("$@")
seq=${args[$SLURM_ARRAY_TASK_ID]}
cd $RSM_ROOT/scripts
python3 -c "import evaluate_semantic as E; k, c = E.gt_voxels('$seq', 0.2); print('$seq GT voxels', len(k))"

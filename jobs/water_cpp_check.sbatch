#!/bin/bash
# C++ min_water_cells vs the Python result (scripts/water_size.py, min 10): 7/9 puddles, 3/10 false regions.
#SBATCH --job-name=rsm-wcpp
#SBATCH --partition=batch-milan,batch-csl,batch-skl
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=20G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export OMP_NUM_THREADS=1
P=$RSM_ROOT/outputs/full/pipeline; cd $RSM_ROOT/scripts; A=""
for s in 00001 00000 00002; do
  read -r cx cy cz half zmin zmax <<< "$(python3 eval_costmap.py $s --extent)"
  $RSM_ROOT/build/rsm/build_costmap $P/$s/w_b2.ohm $P/$s/w_b2_min10.bin --centre $cx $cy $cz --half-size $half --zmin $zmin --zmax $zmax --min-water-cells 10
  A="$A $s $P/$s/w_b2_min10.bin"
done
python3 water_puddles.py $A

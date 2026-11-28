#!/bin/bash
# Full pipeline for one table line "<seq> <run_name> [build_semantic_map options...]": semantic map (keeps the .ohm),
# export of all observed voxels, semantic evaluation and geometry analysis (step 5) with GT checks.
#   sbatch --array=1-N jobs/pipeline.sbatch jobs/<table>.txt      (RSM_BIN env selects a frozen binary)
#SBATCH --job-name=rsm-pipe
#SBATCH --partition=batch-milan,batch-csl,batch-skl
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%A_%a.out
set -e
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
line=$(grep -v '^#' "$1" | grep -v '^\s*$' | sed -n "${SLURM_ARRAY_TASK_ID}p")
read -r seq name opts <<< "$line"
out=$RSM_ROOT/outputs/full/pipeline/$seq
mkdir -p $out
echo "[$seq] $name: $opts"
${RSM_BIN:-$RSM_ROOT/build/rsm/build_semantic_map} $RSM_DATA/$seq $out/$name $opts
$RSM_ROOT/build/rsm/export_voxels $out/$name.ohm $out/${name}_voxels.bin
cd $RSM_ROOT/scripts
python3 evaluate_semantic.py $seq $out/$name --json $out/${name}_eval.json
python3 analyse_geometry.py $out/$name $out/${name}_geometry --seq $seq --gt
# whole-sequence traversability grid (traversability.h) and its water / driven-footprint scores
read -r cx cy cz half zmin zmax <<< "$(python3 eval_costmap.py $seq --extent)"
${RSM_COSTMAP_BIN:-$RSM_ROOT/build/rsm/build_costmap} $out/$name.ohm $out/${name}_costmap.bin --centre $cx $cy $cz \
  --half-size $half --zmin $zmin --zmax $zmax $COSTMAP_OPTS
python3 eval_costmap.py $seq $out/${name}_costmap.bin $out/${name}_costmap_eval.json
# only stale moving voxels removed (maps built with --dynamic-hold H; H read from the run options)
hold=$(echo " $opts " | sed -n 's/.* --dynamic-hold \([0-9]*\) .*/\1/p')
if [ -n "$hold" ]; then
  ${RSM_COSTMAP_BIN:-$RSM_ROOT/build/rsm/build_costmap} $out/$name.ohm $out/${name}_costmap_recent.bin --centre $cx $cy $cz \
    --half-size $half --zmin $zmin --zmax $zmax $COSTMAP_OPTS --dynamic-hold $hold --now-scan $(awk '$1=="scans"{print $2}' $out/${name}_stats.txt)
  python3 eval_costmap.py $seq $out/${name}_costmap_recent.bin $out/${name}_costmap_recent_eval.json
fi
# moving classes kept as obstacles (for maps that clear stale moving objects themselves, --dynamic-hold)
${RSM_COSTMAP_BIN:-$RSM_ROOT/build/rsm/build_costmap} $out/$name.ohm $out/${name}_costmap_keepdyn.bin --centre $cx $cy $cz \
  --half-size $half --zmin $zmin --zmax $zmax $COSTMAP_OPTS --keep-dynamic 1
python3 eval_costmap.py $seq $out/${name}_costmap_keepdyn.bin $out/${name}_costmap_keepdyn_eval.json

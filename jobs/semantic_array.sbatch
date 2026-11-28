#!/bin/bash
# One array task per line of a run table: "<seq> <run_name> [build_semantic_map options...]".
# RSM_BIN (env) selects a frozen binary copy; default build/rsm/build_semantic_map.
# Builds the semantic map into outputs/full/semantic/<seq>/<run_name>* and scores it (<run_name>_eval.json).
#   sbatch --array=1-N jobs/semantic_array.sbatch jobs/<table>.txt
#SBATCH --job-name=rsm-sem
#SBATCH --partition=batch-milan,batch-csl,batch-skl
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%A_%a.out
set -e
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
line=$(grep -v '^#' "$1" | grep -v '^\s*$' | sed -n "${SLURM_ARRAY_TASK_ID}p")
read -r seq name opts <<< "$line"
out=$RSM_ROOT/outputs/full/semantic/$seq
mkdir -p $out
echo "[$seq] $name: $opts"
${RSM_BIN:-$RSM_ROOT/build/rsm/build_semantic_map} $RSM_DATA/$seq $out/$name $opts --dump-decisions 1
rm -f $out/$name.ohm  # maps are re-creatable from the table; keep only the exported voxels
cd $RSM_ROOT/scripts
python3 evaluate_semantic.py $seq $out/$name --json $out/${name}_eval.json

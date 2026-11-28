#!/bin/bash
# Old and new B2 on the same lists. finnwoodlands_shore (lake shore, no model trained on it) is the fair test for both.
#SBATCH --job-name=rsm-ewin
#SBATCH --partition=gpu-v100-32g,gpu-v100-16g,gpu-a100-80g
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export PYTHONPATH=$RSM_ROOT/pydeps HF_HOME=/scratch/work/zhangx29/home_offload/.cache/huggingface
O=$RSM_ROOT/outputs/full/finnwoodlands; cd $RSM_ROOT/scripts
for n in S_b2_gt S_b2_w S_b2_wf; do
  [ -f $RSM_ROOT/runs/$n/final.pt ] || { echo "no final.pt for $n"; continue; }
  python3 eval_seg.py --kind segformer_b2 --ckpt $RSM_ROOT/runs/$n/final.pt \
    --lists finnwoodlands_shore finnwoodlands_test rellis_test rugd_test goose_test --json $O/winter_$n.json
done

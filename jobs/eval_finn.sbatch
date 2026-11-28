#!/bin/bash
# All 9-class models on the FinnWoodlands test list.
#SBATCH --job-name=rsm-finn
#SBATCH --partition=gpu-v100-32g,gpu-v100-16g
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export PYTHONPATH=$RSM_ROOT/pydeps HF_HOME=/scratch/work/zhangx29/home_offload/.cache/huggingface
O=$RSM_ROOT/outputs/full/finnwoodlands; mkdir -p $O; cd $RSM_ROOT/scripts
python3 eval_seg.py --kind hrnet_rellis --lists finnwoodlands_test --json $O/T1_hrnet_orig.json
for m in "T1p_hrnet_RR hrnet" "S_b0_kd segformer_b0" "S_b1_gt segformer_b1" "S_b1_kd segformer_b1" "S_b2_gt segformer_b2" \
         "S_b2_kd segformer_b2" "T5_segf_RR segformer" "T2_m2f_RR mask2former" "T3_dino_RR dinov2"; do
  set -- $m; echo "== $1"
  python3 eval_seg.py --kind $2 --ckpt $RSM_ROOT/runs/$1/final.pt --lists finnwoodlands_test --json $O/$1.json
done

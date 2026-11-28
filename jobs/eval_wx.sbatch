#!/bin/bash
# S_b2_wf (anchor) and S_b2_wx (anchor + GOOSE-Ex) on the same lists. gooseex_val shares scenarios with gooseex_train.
#SBATCH --job-name=rsm-ewx
#SBATCH --partition=gpu-v100-32g,gpu-v100-16g,gpu-a100-80g
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
export PYTHONPATH=$RSM_ROOT/pydeps HF_HOME=/scratch/work/zhangx29/home_offload/.cache/huggingface
O=$RSM_ROOT/outputs/full/finnwoodlands; cd $RSM_ROOT/scripts
python3 eval_seg.py --kind segformer_b2 --ckpt $RSM_ROOT/runs/S_b2_wf/final.pt --lists gooseex_val --json $O/wx_anchor_gooseex.json
python3 eval_seg.py --kind segformer_b2 --ckpt $RSM_ROOT/runs/S_b2_wx/final.pt --lists finnwoodlands_shore rellis_test rugd_test goose_test gooseex_val --json $O/winter_S_b2_wx.json

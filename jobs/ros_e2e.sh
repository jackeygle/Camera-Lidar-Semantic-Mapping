#!/bin/bash
# Full online pipeline with GPU nodes: camera + raw scan replayed -> both segmentation networks -> mapper. Then scored.
#   srun ... --gres=gpu:1 bash jobs/ros_e2e.sh [seq] [first] [last] [student b1|b2] [ckpt run name] [rate]
SEQ=${1:-00001}; FIRST=${2:-0}; LAST=${3:-199}; ST=${4:-b1}; RUN=${5:-S_b1_kd}; RATE=${6:-1.5}
ROOT=/scratch/work/zhangx29/rellis_semantic_mapping; OUT=$ROOT/outputs/dev/ros_e2e; mkdir -p $OUT; P=$OUT/${SEQ}_${FIRST}_${LAST}_$ST
apptainer exec --nv --bind /scratch $ROOT/containers/ros_humble_seg.sif bash -c "
source /opt/ros/humble/setup.bash; source $ROOT/ros2_ws/install/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=\$((RANDOM % 100 + 1)) RCUTILS_LOGGING_BUFFERED_STREAM=0 PYTHONUNBUFFERED=1
python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
ros2 launch rsm_ros rellis_live.launch.py root:=$ROOT seq:=$SEQ first:=$FIRST last:=$LAST student:=$ST \
  weights:=$ROOT/runs/$RUN/final.pt rate:=$RATE output_prefix:=$P 2>&1 | grep --line-buffered -E 'ready|ms/image|ms/scan|saved|scans [0-9]|cost maps|ERROR|Error|rror:|Traceback|process has died'
"
source $ROOT/env.sh > /dev/null 2>&1; cd $ROOT/scripts; python3 evaluate_semantic.py $SEQ $P --json $P.json 2>&1 | tail -6

#!/bin/bash
# Scan/label pairing tests of the ROS node against the offline tool (frames 0..199 of 00000).
cd /scratch/work/zhangx29/rellis_semantic_mapping
for t in "plain|" "latency|label_latency:=0.3" "jitter|label_latency:=0.3 label_stamp_jitter:=0.02"; do
  tag=${t%%|*}; extra=${t#*|}
  echo "######## $tag ($extra)"
  bash jobs/ros_equivalence.sh 00000 199 "$extra" $tag 2>&1 | grep -E "semantic_mapper\]: (scans|saved)|wall time|records|voxels with|done in"
done

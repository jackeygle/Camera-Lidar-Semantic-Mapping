#!/bin/bash
# Re-score saved full maps with the current build_costmap: costmap_v2 (default), _grass1 (--max-grass 1.0),
# _keepdyn (--keep-dynamic 1).   usage: costmap_eval.sh "<seq> <run>" ...
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh; export OMP_NUM_THREADS=1
cd $RSM_ROOT/scripts
for job in "$@"; do
  set -- $job
  out=$RSM_ROOT/outputs/full/pipeline/$1
  read -r cx cy cz half zmin zmax <<< "$(python3 eval_costmap.py $1 --extent)"
  for v in "v2:" "v2_grass1:--max-grass 1.0" "v2_keepdyn:--keep-dynamic 1" "v2_keepdyn_grass1:--keep-dynamic 1 --max-grass 1.0"; do
    tag=${v%%:*}; opts=${v#*:}
    $RSM_ROOT/build/rsm/build_costmap $out/$2.ohm $out/${2}_costmap_$tag.bin --centre $cx $cy $cz --half-size $half \
      --zmin $zmin --zmax $zmax $opts > /dev/null
    echo -n "$1 $2 $tag: "; python3 eval_costmap.py $1 $out/${2}_costmap_$tag.bin $out/${2}_costmap_${tag}_eval.json
  done
done

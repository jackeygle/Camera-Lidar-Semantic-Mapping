#!/bin/bash
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh; O=$RSM_ROOT/outputs/dev/ros_e2e
B=$RSM_ROOT/bin/build_semantic_map_20261027_2301
Z="--target points --occlusion zbuffer --zb-cell 32 --zb-tol-abs 0.5 --zb-tol-rel 0.1 --sky-free 1 --last 149"
$B $RSM_DATA/00001 $O/cli_cam $Z --labels pylon_camera_node_label_s_b1_kd | tail -2 | head -1 | cut -c1-120
$B $RSM_DATA/00001 $O/cli_sep $Z --labels pylon_camera_node_label_s_b1_kd --lidar-labels os1_cloud_node_salsanext --lidar-conf 1 --lidar-store separate | tail -2 | head -1 | cut -c1-120
cd $RSM_ROOT/scripts; python3 - <<PY
import numpy as np
from evaluate_semantic import REC, CLASS_IDS, pack
import rellis as R
O="$O/"
def load(n):
    r=np.fromfile(O+n+"_semantic.bin",dtype=REC); return pack(np.floor(r["xyz"]/0.2)), CLASS_IDS[r["count"].argmax(1)], r
res={}
for n in ["cli_cam","cli_sep","00001_0_149_b1"]:
    k,c,r=load(n); res[n]=(k,c); u,m=np.unique(c,return_counts=True); print(n,len(k),{R.NAMES[int(a)]:int(b) for a,b in zip(u,m)})
kc,cc=res["cli_cam"]
for n in ["cli_sep","00001_0_149_b1"]:
    k,c=res[n]; _,a,b=np.intersect1d(kc,k,return_indices=True)
    print(n,"on camera voxels",len(a),"same label as camera-only",round(float((cc[a]==c[b]).mean()),4))
PY

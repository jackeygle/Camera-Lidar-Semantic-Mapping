#!/bin/bash
#SBATCH --job-name=rsm-wprep
#SBATCH --partition=batch-milan,batch-csl
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --output=/scratch/work/zhangx29/rellis_semantic_mapping/logs/slurm/%x-%j.out
source /scratch/work/zhangx29/rellis_semantic_mapping/env.sh
cd $RSM_ROOT/scripts
python3 prepare_gooseex.py
cd $RSM_ROOT/data/waterdataset && mkdir -p extracted && unzip -q -n raw/water_v2.zip 'water_v2/training_imgs/*' 'water_v2/training_labels/*' -d extracted
cd $RSM_ROOT
python3 -I - <<'PY'
import glob, os, random
import cv2, numpy as np
root = "data/waterdataset/extracted/water_v2/"
ade = sorted(glob.glob(root + "training_imgs/ADE20K/*"))
riv = sorted(glob.glob(root + "training_imgs/river_segs/*"))
print("ADE20K", len(ade), "river", len(riv))
r = random.Random(3)
cells = []
for p in r.sample(ade, 15) + r.sample(riv, 5):
    im = cv2.imread(p)
    lab = next((q for q in [p.replace("training_imgs", "training_labels").rsplit(".", 1)[0] + e for e in (".png", ".jpg")] if os.path.exists(q)), None)
    im = cv2.resize(im, (240, 160), interpolation=cv2.INTER_AREA)
    if lab:
        m = cv2.resize(cv2.imread(lab, 0), (240, 160), interpolation=cv2.INTER_NEAREST) > 127
        im[m] = (0.5 * im[m] + 0.5 * np.array([255, 120, 0])).astype(np.uint8)
    cells.append(im)
rows = [np.hstack(cells[i:i + 5]) for i in range(0, 20, 5)]
cv2.imwrite("outputs/full/water/waterv2_samples.png", np.vstack(rows))
PY

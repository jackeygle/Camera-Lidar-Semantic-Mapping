# Camera + lidar fusion improvements (2026-10-27)

Four changes to how the map combines camera and lidar, each tested against the RELLIS GT. Scripts: `water_cues.py`,
`summarise_fusion.py`, `consistency_check.py`, `eval_costmap.py`, `plot_fusion.py`; job tables
`jobs/fusion_{sep,water,dynamic*}.txt`.

Voxel layer is now 48 bytes: camera votes [18], lidar-label votes [18], water return counts [2], reserved.
`<prefix>_semantic.bin` keeps its 24-byte record (fused counts + the two return counts); with default options the new
binary writes byte-identical files to the old one.

## 1. Water: camera finds the puddle, lidar finds its extent

* Missing lidar returns (expected over water) do not mark RELLIS puddles: they return like ground (no-return share
  0.008 on water vs 0.010 elsewhere).
* Intensity does: at 5–12 m, median intensity grass 0.0064, mud 0.0063, puddle 0.0042, water 0.0014. It falls with
  range, so only returns at 4–12 m count; "dark" = below 0.002.
* Lidar alone is not specific (precision ~1 %: wet or shaded ground is dark too). Next to a camera water cell it is:
  ground cells within 1 m of camera water with ≥ 30 % dark returns become water.

Water IoU, traversability grid (C++ `traversability.h`), whole sequence:

| Map | 00000 | 00001 | 00003* | 00004* |
|---|---:|---:|---:|---:|
| Camera labels, camera water only | 0.349 | 0.161 | 0.216 | 0.272 |
| Camera labels, + lidar growth | **0.425** | **0.208** | **0.359** | **0.409** |
| Camera + lidar labels (separate), camera water only | 0.345 | 0.126 | 0.435 | 0.436 |
| Camera + lidar labels (separate), + lidar growth | **0.369** | **0.179** | **0.494** | **0.514** |

\* SalsaNext was trained on 00003/00004: lidar-label rows optimistic there. Figure: `figures/fusion_water_00004.png`.

## 2. Separate camera and lidar counts (camera priority)

Held-out frames pooled (00001, 00000 1706–2846, 00002 2158–4146), 4 navigation groups:

| Human camera labels + SalsaNext | Voxels | Acc | mIoU | Acc in camera region |
|---|---:|---:|---:|---:|
| Camera only | 338,438 | 0.899 | 0.542 | 0.899 |
| Joint vote, lidar weight 1 | 4,167,485 | 0.866 | 0.582 | 0.891 |
| Joint vote, lidar weight 0.25 + weighted votes | 4,167,485 | 0.867 | 0.583 | 0.894 |
| Lidar only outside the camera FOV | 4,079,573 | 0.867 | 0.584 | 0.890 |
| **Separate counts, camera priority** | 4,167,485 | 0.867 | **0.589** | **0.899** |

Same pattern with HRNet camera labels (camera region 0.884 = camera only). Lidar labels add 12× coverage without
changing anything the camera labelled. Full table: `fusion_item2.md`.

## 3. Geometry–semantic consistency

Labelled voxels binned by height above the mapped ground (`outputs/full/consistency/`). Re-labelling by height does
not help consistently: RELLIS grass reaches ~1 m (ground-type labels at 0.3–1 m are 76–89 % correct with camera labels; 43 % with SalsaNext on 00001, where its errors are not height-related either) and bushes reach
the ground. Re-labelling ground-type voxels > 0.5 m changes accuracy by −0.2 to +0.7 points depending on the
sequence; > 1 m: 0 to +0.15 (few voxels). Not adopted. Kept as an optional cost-map safety rule only: `--max-grass 1.0` makes grass
taller than 1 m lethal (costs +0.2–0.8 points of false lethal on the driven path; its benefit cannot be measured
without obstacle GT).

## 4. Moving objects

The old cost map dropped every person/vehicle voxel to remove trails of people walking ahead of the vehicle. Checked
against the GT person/vehicle points of every scan (2–20 m): 92–94 % fall in occupied voxels, but 80–82 % are
labelled person/vehicle, so **dropping moving classes also removes ~80 % of the people standing in front of the
vehicle now** (only 12 % stay obstacles).

New (`--dynamic-hold 10`): every person/vehicle vote stamps its voxel with the scan number. The cost map drops a
moving-labelled voxel only when its last such vote is more than 10 scans (1 s) old; the map itself also clears stale
moving voxels with free-space updates (keeping their labels).

| Cost map rule | Driven path marked lethal 00000 | 00001 | GT people now present kept as obstacles 00000 | 00001 |
|---|---:|---:|---:|---:|
| Drop all moving voxels (old) | 5.0 % | 5.0 % | 12.2 % | 12.4 % |
| Keep all, no clearing | 31.7 % | 33.7 % | 92.3 % | 94.2 % |
| Keep all, map clearing only | 7.4 % | 12.6 % | 92.3 % | 94.1 % |
| **Drop only stale moving voxels + map clearing** | **5.0 %** | **5.0 %** | **92.2 %** | **94.0 %** |

Figure: `figures/fusion_dynamic_00001.png`. Dead ends on the way (each a full run, `jobs/fusion_dynamic*.txt`):
zeroing the labels when clearing (12.3 %), expiring only the moving labels (8.8 % / 12.2 %: under camera priority the
camera's few old "person" votes outlived the lidar's grass votes, and a person's head left above cleared legs became an
overhead obstacle). The accumulated person votes are the best trail evidence, so they are kept and only their age is
used. Map clearing alone leaves 7–13 % because re-hit trail voxels (grass, mislabelled returns) stay occupied.

## Defaults now recommended

`--lidar-store separate --water-dark 0.002 (RELLIS Ouster scale) --dynamic-hold 10` with SalsaNext (confidence) and
z-buffer 32 px; cost map `--dynamic-hold 10 --now-scan N` (ROS node: automatic). Cost of the additions per scan:
water statistics ~7 ms, moving-object bookkeeping negligible. ROS node rebuilt and re-checked against the offline tool
(7 of 195k labels differ, TF rounding, as before).

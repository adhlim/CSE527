# 2026-11-18 — Calibration versus learning, three seeds

Purpose: give the calibration-vs-learning comparison of the report a seed spread and a fair calibration reference.
No new method: `train.py` and `train_proj.py` of the 2026-11-14 experiments are run unchanged with seeds 0, 1, 2.

## Ladder (what is trained)
| step | projection | thresholds | runs |
|---|---|---|---|
| 1 | none (64-D) | trained | 4 and 8 levels with relaxed XOR (`l1`) and index-L2 (`l2`), 16 levels with `l2` |
| 2 | PCA 32-D and 48-D, fixed | trained | 16 levels (`edges`) |
| 3 | PCA 32-D and 48-D start, trained | trained | 16 levels (`both`) |
Hyper-parameters are the ones selected on 2026-11-14 (tau 0.03 / 0.02, lr 2e-3; lr_W 1e-3; 3,000 steps);
checkpoint = best on the 192 development pairs. Seed 0 reproduces the 2026-11-14 run exactly
(development precision 65.9826 at step 1500 for 4 levels, `l2`).

## Evaluation (`eval_seeds.py`, `summarize.py`)
Exact evaluator of 2026-11-14 on COCO synthetic (192 pairs) and HPatches (580 pairs). Calibration references are
evaluated by the same code: 64-D quantile; PCA + quantile; PCA + percentile (reproduces 58.68 of 2026-11-15_review_checks).
Intervals: 95 % paired bootstrap over the 116 HPatches sequences of (mean over seeds of learned) - calibration.

## Results (precision at 3 px, HPatches / COCO; learned = mean of 3 seeds) — `table_learning.csv`
Calibration = best calibration rule on HPatches for the row (rule in brackets). CI = 95 % interval of the HPatches
difference learned - calibration.
| code | bytes | distance | calibration | thresholds learned | projection + thresholds learned |
|---|---|---|---|---|---|
| 64-D, 2 bit | 16 | Hamming | 56.20 / 65.67 (quantile) | 56.19 / 65.96 (CI -0.14..0.12) | |
| 64-D, 2 bit | 16 | index-L2 | 57.59 / 66.84 (quantile) | 57.55 / 66.82 (CI -0.13..0.07) | |
| 64-D, 3 bit | 24 | Hamming | 58.51 / 68.64 (quantile) | 58.51 / 68.64 (= start, see below) | |
| 64-D, 3 bit | 24 | index-L2 | 59.55 / 69.23 (Lloyd-Max) | 59.51 / 69.29 (CI -0.14..0.05) | |
| 64-D, 4 bit | 32 | index-L2 | 60.25 / 70.05 (percentile) | 60.02 / 70.00 (CI -0.31..-0.15) | |
| PCA 32-D, 4 bit | 16 | index-L2 | 58.68 / 69.07 (percentile) | 58.95 / 69.66 (CI 0.12..0.43) | 57.94 / 70.44 (CI -0.94..-0.54) |
| PCA 32-D, 4 bit | 16 | recon. cosine | 59.10 / 69.54 (quantile) | 58.97 / 69.43 (CI -0.22..-0.04) | 58.10 / 70.20 (CI -1.22..-0.78) |
| PCA 48-D, 4 bit | 24 | index-L2 | 58.91 / 67.28 (percentile) | 59.62 / 69.95 (CI 0.35..1.09) | 58.37 / 70.52 (CI -0.94..-0.12) |
| PCA 48-D, 4 bit | 24 | recon. cosine | 59.97 / 70.05 (quantile) | 59.72 / 69.86 (CI -0.34..-0.17) | 58.56 / 70.26 (CI -1.62..-1.21) |
Seeds agree within 0.25 points in every cell.

## Reading notes
- Training always starts from quantile thresholds. Where another rule is the better calibration (Lloyd-Max at 64-D
  3 bit, percentile at 64-D 4 bit and for PCA + index-L2) the learned code is compared with that rule.
- 64-D, 3 bit, relaxed XOR (`L8_l1`, tau 0.03, lr 2e-3): development precision fell from 67.51 to about 66.94 in all
  three seeds, so the best-on-development checkpoint is step 0 and the "learned" thresholds are the quantile start.
  One diagnostic run with lr 5e-4 (`diagnostic_L8_l1_lr0.0005/`) also never exceeded the start (67.44 at step 3000).
  These hyper-parameters were chosen for 4 levels and not tuned for 8.
- 64-D 4 bit (`L16_l2`) and PCA 48-D use the hyper-parameters of the 8-level / 32-D runs, not tuned.
- The three `L8_l1` runs were trained in the cloud workspace (a run needs about 220 s, more than the 180 s limit of the
  desktop VM shell) with the same `train.py`, data and JAX 0.6.2; everything else ran on the laptop VM.
  Seed 0 of `L4_l2` on the laptop VM reproduces the 2026-11-14 Colab run exactly.
- JAX 0.6.2 was installed on the laptop VM with `pip install --user jax==0.6.2`.
- HPatches and COCO are validation sets; MegaDepth is not used here.

## Files
`results_thresholds/`, `results_projection/` (logs, edges / models), `validation/per_pair_*.csv.gz`,
`summary.csv` (every config and distance), `table_learning.csv`, and `paper/report/tab_learning.tex` (generated).

# 2026-11-15 — Review checks (fairness and robustness questions)

Purpose: answer reviewer-style questions about fairness of the comparison (same data, same distance, same metric),
robustness of the validation numbers, and statistical support of the held-out result. No configuration is selected here.
The MegaDepth part (`../2026-11-14_megadepth1500/posthoc/`) is a POST-HOC analysis and is not part of the pre-registration.

## Fixed
2026-10-14 XFeat cache (HPatches 580 pairs, max side 640, top-k 1000, homography rescaled as S2·H·inv(S1), keypoints in
resized-image pixels), exact MNN with the smallest index on ties, 3 px reprojection threshold, code rule = count of x > edge.

## Changed / computed
1. `validation_robustness.py` (re-reads per-pair files of earlier experiments, no new matching):
   pooled precision, mean of per-pair precision, illumination / viewpoint split, mutual and correct counts for 18 key
   configurations; paired bootstrap over the 116 HPatches sequences (2000 resamples) for 16 differences.
2. `new_checks.py` + `summarize_new_checks.py` (new matching runs on HPatches):
   tie sensitivity (keypoints permuted, 2 seeds), 1-bit scalar codes (8 bytes), calibration-set size.
3. `../2026-11-14_megadepth1500/posthoc/posthoc_paired.py`: paired bootstrap over the 1500 pairs (1000 resamples)
   and per-scene AUC@10.

## Results (HPatches precision @3px, %)
Matched comparison at 16 bytes (32-D x 4 bit), same projection start, same distance:
| distance | PCA + quantile (start) | thresholds learned | projection + thresholds learned |
|---|---|---|---|
| index-L2 | 57.28 | 58.94 (+1.66, CI 1.38..1.94) | 58.01 (+0.73, CI 0.53..0.94) |
| reconstruction cosine | 59.10 | 59.02 (-0.07, CI -0.18..0.03) | 58.16 (-0.94, CI -1.16..-0.72) |
PCA + percentile thresholds with index-L2 gives 58.68; learned thresholds are +0.26 above it (CI 0.10..0.42).
=> The earlier statement "the learned projection is 1.1 below PCA" compared index-L2 (learned) with reconstruction
cosine (PCA). With the distance matched, learning improves the integer index-L2 distance over its quantile start and
brings it to the level of training-free reconstruction cosine; it does not exceed it.
64-D, 2 bit: learned - quantile thresholds = -0.08 (CI -0.19..0.04), as reported before.

Other differences (pooled precision, sequence bootstrap 95 % CI): quantile - uniform at 2 bit 5.17 (4.69..5.67);
PCA 32-D x 4 bit - scalar 2 bit 1.51 (1.22..1.80); GFR - PCA 0.02 (-0.06..0.09); PQ(PCA rot.) - PCA+scalar 0.21 (0.06..0.36);
PQ rotation - no rotation 2.11 (1.89..2.33); 4-bit scalar - float -0.34 (-0.44..-0.25); 3 bit index-L2 - index-L1 0.95 (0.82..1.09).
Rankings are the same with the mean of per-pair precision and within illumination and viewpoint sequences
(`results/hpatches_key_configs.csv`); the PCA gain at 16 bytes comes mostly from viewpoint sequences (45.73 -> 48.76;
illumination 66.50 -> 66.90).

Calibration size (thresholds and PCA refitted): with ~12, ~48, ~96 (two disjoint halves) and 192 images the precision of
2-bit quantile, 4-bit percentile and PCA 32-D x 4 bit changes by at most 0.12.

1-bit scalar (64-D, 8 bytes): 48.69 (median threshold, Hamming), 48.62 (uniform). Below PCA + scalar (53.73), PQ (52.64) and
the learned projection (53.25) at 8 bytes.

Ties: share of query rows with a tied minimum: 1 bit 20.9 %, 2 bit uniform 17-18 %, 2 bit quantile L1 9.1 % / L2 4.6 %,
3 bit quantile L1 4.6 % / L2 1.1 %. Permuting the keypoint order lowers precision by 0.02-0.24 (quantile, 2-3 bit),
0.5 (uniform, 2 bit) and 0.65 (1 bit): XFeat returns keypoints in score order, so "smallest index" favours stronger
keypoints. Rankings do not change; coarse codes are slightly favoured by the rule.

MegaDepth-1500, setting A, AUC@10 (post-hoc, paired bootstrap over pairs): see `posthoc/paired_bootstrap.csv`.
Clear: quantile - uniform +7.36 (6.30..8.41), PCA - 2-bit scalar +3.83 (2.84..4.77), recon. cosine - index-L1 +1.18 (0.39..1.99),
16-byte PCA - float -1.43 (-2.23..-0.69). Not separated from zero: 32-byte - float -0.62 (-1.31..0.03), index-L2 - index-L1
+0.59 (-0.14..1.37; clear in setting B), PQ - PCA -0.56, learned projection - PCA -0.12, learned - quantile thresholds +0.10,
GFR - PCA -0.09. Both scenes (600 / 900 pairs) show the same direction for the clear effects.

## Added later on 2026-11-15
PQ refitted on all 191,581 calibration descriptors (`pq_fullcal.py`; same seed, iterations, rotation; the 65,536-point
codebooks reproduce the earlier numbers exactly): HPatches / COCO precision changes by +0.22 / +0.32 at 8 bytes,
+0.06 / -0.05 at 16 bytes (HPatches interval -0.05..0.18) and +0.05 / +0.01 at 32 bytes (`results/pq_fullcal_summary.csv`).
The subset did not disadvantage PQ at 16-32 bytes.

GFR degree-2 path (`gfr_check.py`, function taken unchanged from `fit_projections.py`): on synthetic data with k latent
variables and all their pairwise products (k = 4, 6, 8), the residual variance after k steps is 5e-6..6e-5 of the total
for GFR degree 2, but 6.5 %, 10.5 %, 14.2 % (= the product variance) for PCA and for GFR degree 1; the first k GFR directions
span the true latent subspace within 0.5 degrees. So the implementation removes degree-2 multilinear dependence as intended.
This is a functional check, not a comparison with the authors' code.

GFR vs PCA on SIFT (`gfr_sift.py`, float 32-D / 16-D, cosine, HPatches 580 pairs): residual variance before step 32 is
11.6 % (GFR) vs 21.1 % (PCA); precision 58.13 vs 57.78 at 32-D (+0.35, interval 0.25..0.46) and 53.38 vs 53.16 at 16-D
(+0.22, 0.10..0.34). On XFeat the difference was 0.02. Direction agrees with the GFR paper (gain on SIFT, little on a learned
descriptor); sizes are not compared with the paper because protocols differ.

## Limits
- Bootstrap treats sequences (HPatches) or pairs (MegaDepth) as independent; MegaDepth pairs share images and come from two
  scenes, so the intervals are optimistic. Validation intervals do not remove the selection effect.
- Calibration subsets are contiguous blocks of descriptors (image order), not re-extracted image sets.
- Not done: GFR check against the authors' code (not available); speed of PQ and of packed 2-/3-bit codes.
  Speed of the PCA-based codes: see `../2026-11-15_speed_pca`.

## Run
python validation_robustness.py
python new_checks.py ../../data/2026-10-14_regen_cache ../2026-11-08_fair_speed/inputs/orig_code results 0 200   (then 200 400, 400 580)
python summarize_new_checks.py
(in ../2026-11-14_megadepth1500)  python posthoc/posthoc_paired.py results_colab posthoc

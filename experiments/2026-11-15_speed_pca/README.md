# 2026-11-15 — Speed of PCA-based codes and XFeat extraction time

Purpose: the report recommends PCA 32-D x 4 bit (16 bytes) below 4 bits per dimension but had no timing for it
(review questions 26, 27). This measures, at the NumPy/BLAS level, the two-image matching time of the PCA-based codes
against float, and the XFeat extraction time so that the share of matching in the whole pipeline is known.
Also checks a statement of the report: XFeat returns keypoints in non-increasing score order.
Diagnostic only: nothing is tuned or selected.

## Fixed
`inputs/frozen_configs.npz` (pre-registered file, sha256 8666ae9e...), 42 HPatches validation pairs (every 14th pair of the
2026-10-14 XFeat cache, 21 illumination / 21 viewpoint, ~1000 keypoints per image), exact MNN with the smallest index on ties,
2 threads, 3 warm-ups + 9 repeats per pair and method, method order rotated per pair, medians.
Every arm must return exactly the MNN of `md_configs.match` on every pair (assert) and its stored array must have the claimed size.

## Changed
| arm | bytes | registered config | stored form -> matching |
|---|---|---|---|
| float_blas | 256 | C0 | float -> one GEMM |
| pca32_float | 128 | C14 | 32-D float -> one GEMM |
| scalar4bit_L2 | 32 | C2 | packed 4-bit codes -> unpack, GEMM on codes |
| pca32_4bit_recon | 16 | C9 | packed 4-bit codes -> unpack, table look-up, normalise, GEMM |
| lproj32_4bit_L2 | 16 | C13 | packed 4-bit codes -> unpack, GEMM on codes |
Extraction: XFeat (pinned commit) on the two images in the repository's `assets/`, longest side 640, top-k 1000, 3 warm-ups + 15 repeats.

## Rule fixed before the Colab runs
The notebook is run twice. If the total-time ratio to float of any arm differs by more than 10 % between the two runs,
the timings are not reported in the paper and the item stays in the limitations.

## Limits (known before running)
- All arms are NumPy. Encoding uses a broadcast comparison and matching is dominated by the argmin over the distance
  matrix, so these numbers are not comparable with the C++ AVX2 rows of `2026-11-08_fair_speed`, and an optimised
  encoder would be faster. They show whether the codes are faster *without* special kernels.
- 42 pairs, one CPU type per run; extraction timed on two images.
- Not measured: PQ, packed 2-/3-bit codes, large-database search for these arms.

## Results
`results_local_check/`: run on the shared local VM only to check that the code runs and the asserts pass (NOT reported).
Colab, 2026-11-15, Intel Xeon 2.20 GHz, 2 runs (`results_colab/run_20261115_052923`, `run_20261115_053229`; copy the Drive folder
`results_colab/` here). Rule check: largest difference of a ratio between the runs 4.9 % (<= 10 %), so the timings are reported.
| arm | bytes | encode ms | match ms | total ms | total vs float | match vs float |
|---|---|---|---|---|---|---|
| float_blas | 256 | 0.00 | 9.03 / 9.44 | 9.04 / 9.61 | 1.00 | 1.00 |
| pca32_float | 128 | 0.49 / 0.49 | 8.22 / 8.62 | 8.95 / 9.32 | 1.01 / 1.03 | 1.10 / 1.10 |
| scalar4bit_L2 | 32 | 9.95 / 9.97 | 13.80 / 14.21 | 24.32 / 24.77 | 0.37 / 0.39 | 0.66 / 0.66 |
| pca32_4bit_recon | 16 | 4.06 / 4.07 | 9.69 / 10.21 | 14.35 / 14.54 | 0.63 / 0.66 | 0.93 / 0.92 |
| lproj32_4bit_L2 | 16 | 5.38 / 5.36 | 12.42 / 12.89 | 18.40 / 18.83 | 0.49 / 0.51 | 0.73 / 0.73 |
(run 1 / run 2; medians over 42 pairs.) XFeat extraction: 106.7 / 104.3 ms per image (interquartile range 104-193 ms in run 1,
103-108 ms in run 2); float matching is 4.1 / 4.4 % of two extractions + matching. Scores non-increasing: true for both images
in both runs. All arms returned exactly the MNN of `md_configs.match` on every pair.
Reading: without dedicated kernels the packed codes are slower than float (encoding cost, and the argmin over the distance
matrix dominates matching, so halving the dimension gives 1.10x at most). The benefit of these codes is memory.

## Run
Colab: open `2026-11-15_speed_pca.ipynb`, CPU runtime, run all; restart and run all once more.
Local check: `python run_speed_pca.py inputs/hpatches_pairs_subset.npz inputs/frozen_configs.npz results_local_check`
Rebuild the pair subset: `python make_subset.py ../../data/2026-10-14_regen_cache ../2026-11-08_fair_speed/inputs/orig_code`

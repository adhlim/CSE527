# 2026-11-17 — Speed of the storage formats chosen for the report

Purpose: fill the speed cells of the report's memory/speed table for the formats fixed on 2026-11-17:
thermometer codes at 2, 3 and 4 bits (24, 56, 120 B) and packed codes at 4 and 8 bits (32 B L2, 64 B int8 dot).
Speed only. No accuracy experiment, no selection. Kernels, encoders, float baselines and timing protocol are
imported unchanged from `2026-11-08_scaling` (1-NN) and `2026-11-08_fair_speed` (two-image).

## New code
- `run_nn.py`: 1-NN search; adds thermometer with 3 and 15 planes (the kernel already takes the number of planes).
- `run_two_image.py`: two-image mutual matching; thermometer via the unchanged 2026-10-14 `ThermometerVariant`
  with 4, 8, 16 levels; adds a packed 4-bit L2 distance inside the fused MNN loop of `speed_kernels`
  (distance copied from `scale_kernels`) and a C++ nibble packer.
- Both scripts take one chunk per call because the desktop VM shell stops a command after 180 s and does not keep
  background jobs (`_discarded/interrupted_run1.log` is a first attempt killed that way). `summarize*.py` merge chunks.

## Verification
- 1-NN: every arm equals a NumPy reference exactly (70 queries x 5,003 entries, plus N = 1, 3, 4097), each call.
- Two-image: first 20 pairs of each chunk equal a NumPy MNN reference; on all 580 pairs the thermometer arms give
  the matches of the byte index-L1 kernel and the packed arm those of the byte index-L2 kernel.
- Pooled HPatches precision of the timed arms reproduces the accuracy matrix:
  float 60.59, int8 60.58, packed 4 bit 60.25, thermometer 56.20 / 58.51 / 59.13.

## Machine
Desktop VM on the laptop: Intel Core Ultra 7 155H, 2 vCPU (one core, two threads), 2 threads, 2026-11-17.
Power state was not checked.

## Results (speed-up over float; >1 is faster)
| format | B | two-image, total incl. encoding (580 HPatches pairs) | 1-NN, N >= 65,536 (2 runs x 3 sizes) |
|---|---:|---:|---:|
| thermometer 2 bit | 24 | 2.33 | 2.50-2.95 |
| thermometer 3 bit | 56 | 1.39 | 1.20-1.37 |
| thermometer 4 bit | 120 | 0.71 | 0.52-0.56 |
| packed 4 bit, L2 | 32 | 1.24 | 1.66-1.75 |
| packed 8 bit (int8 dot) | 64 | 0.61 | 1.55-1.68 |

## Reading notes
- Thermometer time is proportional to the number of bit planes (1-NN at N = 524,288: 353 / 727 / 1613 ms for
  3 / 7 / 15 planes), so the format is faster than float only up to 3 bits.
- Session-to-session variation is large. On the same laptop the float 1-NN baseline was 16-28 % slower than on
  2026-11-07 (882 vs 724 ms at N = 524,288) while the integer kernels were 0-8 % slower, so today's 1-NN ratios
  are higher than the 2026-11-07 ones (thermometer 3 bit 1.03-1.26, packed 4 bit 1.36-1.54, int8 1.31-1.52).
- Machine-to-machine variation is larger still. The 2026-11-08 two-image run on Colab (Xeon 2.20 GHz) gave
  int8 1.13x and thermometer 3 bit 1.25x; here int8 is 0.61x and thermometer 3 bit 1.39x. NumPy's float GEMM for
  1000 x 1000 takes 1.9 ms here against 4.6 ms on Colab, while the int8 kernel gains much less.
- Two-image timings are noisy: within the 9 repetitions of one pair, max/min has a median of about 1.5
  (3.0 for int8). Medians over 580 pairs are reported.

## Speed by threshold rule (`run_nn_rules.py`, `summarize_rules.py`, `results_rules_run1/2`, `summary_rules.csv`)
Report table "fastest distance with a kernel" = formats (columns) x six threshold rules (rows), 1-NN search,
N = 65,536 and 262,144, two runs; each speed-up uses the float time of its own call.
New kernels (verified exactly against NumPy on every call): packed 4-bit index-L1; byte index-L2 valid to 256 levels
(16-bit widening). Not timed, no kernel: index-L2 / reconstruction cosine on thermometer bits, reconstruction cosine
on packed codes.
- The rule does not change speed: within a column the six medians differ by 5-17 %, while the same cell varies
  by about +-15 % between runs (float time per call varied from 320 to 485 ms at N = 262,144).
- Packed 4 bit: index-L1 and index-L2 tie (1.32 vs 1.34). Packed 8 bit: index-L1 1.83, index-L2 1.04.
- Thermometer: 2.24 / 1.14 / 0.55 for 2 / 3 / 4 bit (pooled over rules; earlier the same day 2.5-3.0 / 1.2-1.4 / 0.5-0.6).

## Rerun everything in one sitting (laptop on AC power, other programs closed)
Each line is one call of at most ~2.5 min. `C=../../data/2026-10-14_regen_cache`, new output folders per day.
```
for g in thermo packed4 packed8; do python run_nn_rules.py $C OUT 65536 $g; done
for g in thermo2 thermo3 thermo4 packed4 packed8; do python run_nn_rules.py $C OUT 262144 $g; done   # repeat for a second OUT
python summarize_rules.py OUT1 OUT2            # rewrites paper/report/tab_speed_rules.tex
python run_two_image.py $C OUT2I 0 145; python run_two_image.py $C OUT2I 145 360; python run_two_image.py $C OUT2I 360 580
python summarize_two_image.py OUT2I
```
The report table currently shows the single fastest distance per cell (TIE = 1.0 in `summarize_rules.py`); for packed
4 bit the winner alternates between L1 and L2 across rules because the two are within run-to-run noise.

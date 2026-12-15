# SuperPoint 256-d exact-MNN matching speed (native Windows, 2026-12-05)
Intel Core Ultra 7 155H (16 cores / 22 threads, hybrid), 31.5 GB, plugged in (battery status 2 during all runs, Balanced plan
381b4222-..., hypervisor_present=true), g++ 16.2.0 -O3 AVX2/FMA/POPCNT/OpenMP. 1 query image (1000 desc) vs K images, median of 3 reps (+1 warm-up).
Descriptors: real SuperPoint (228 images pool, tiled when K > 228). Thermometer Hamming MNN == byte L1 MNN verified for every K.
Arms: float 1024 B/desc (FMA dot), byte8_L1 256 B/desc (sad_epu8), thermo_popcnt 224 B/desc (scalar 64-bit POPCNT, not hand-vectorised).

Median ms at K=1000 images (1M descriptors): 
| threads | float | byte L1 | thermo popcnt | float/L1 | float/popcnt |
|---|---|---|---|---|---|
| 1 | 9805 | 3945 | 8619 | 2.49x | 1.14x |
| 4 | 3336 | 1578 | 3147 | 2.11x | 1.06x |
| 8 | 3004 | 1257 | 2540 | 2.39x | 1.18x |
Across K=1..1000: byte L1 is 2.1-3.0x faster than float; popcnt 1.0-1.5x. Memory 4.0x (L1) / 4.6x (thermo) smaller than float.
Caveats: 4T/8T runs are noisy (hybrid P/E cores, VBS/hypervisor; IQR up to ~80-190 ms at K=1000); thread scaling is poor (memory/hybrid cores).
Compared with 64-d XFeat (3.1-4.1x), the gain is smaller at 256-d because float FMA also streams well; the popcount path needs an AVX2 (pshufb) popcount to be competitive.

## Run 2 (same machine, plugged in, battery status 2 throughout): added thermo_avx2 (nibble-LUT pshufb popcount, 7 ymm), results_native/
Median ms at K=1000 and speed-up vs float:
| threads | float | byte L1 | thermo AVX2 | thermo scalar popcnt | L1 x | AVX2 x | scalar x |
|---|---|---|---|---|---|---|---|
| 1 | 10006 | 4014 | 5351 | 8819 | 2.49 | 1.87 | 1.13 |
| 4 | 3685 | 1589 | 2200 | 3258 | 2.32 | 1.67 | 1.13 |
| 8 | 3178 | 1304 | 1523 | 2651 | 2.44 | 2.09 | 1.20 |
AVX2 popcount makes the thermometer 1.6-2.6x faster than float (scalar popcnt: 1.0-1.8x) at 4.6x smaller storage (224 B vs 1024 B), but on this CPU it stays
slower than byte L1 (256 B, ~2.1-3.0x). (A 1-thread run in the cloud container showed AVX2 faster than byte L1; not reproduced natively.)
All arms give identical MNN sets (thermometer == byte L1 verified at every K). 4T/8T IQRs are large (hybrid cores, hypervisor present).

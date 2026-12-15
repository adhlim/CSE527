# Native Windows matching speed (2026-12-03, AC power, plugged in for the whole run)
Intel Core Ultra 7 155H (16 cores / 22 threads), 31.5 GB RAM, Windows 10.0.26300, MinGW-W64 g++ 16.2.0 (-O3, AVX2+FMA, OpenMP, OMP_PROC_BIND=true).
Windows reports hypervisor_present=true (virtualization-based features on). Power plan GUID = Balanced; the Win11 "power mode" overlay was set by the user (not recorded).
Query: 1000 XFeat descriptors vs K images x 1000 descriptors. Exact MNN. 3 repeats (K>=5000: no warm-up). K>1543 tiled (speed only). Diagnostic, not a selection.
Speedup = float_cpp_fused median / byte8_L1 median.

| images | float 1T | L1 1T | x | float 8T | L1 8T | x | float MB | byte MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.65 s | 0.16 s | 4.09 | 0.25 s | 0.075 s | 3.29 | 25.6 | 6.4 |
| 1000 | 11.97 s | 3.06 s | 3.91 | 4.01 s | 1.18 s | 3.41 | 256 | 64 |
| 5000 | 63.1 s | 16.7 s | 3.78 | 20.5 s | 6.66 s | 3.07 | 1280 | 320 |
| 10000 | 135.6 s | 35.3 s | 3.84 | 42.8 s | 13.9 s | 3.08 | 2560 | 640 |
Full tables: native_t1.csv, native_t4.csv, native_t8.csv in results_native/. Earlier run on battery/Balanced kept in results_native_battery_balanced_quick/.

NOTE: the database contained exact copies of the query image (only 946 distinct descriptor sets exist in the cache), so the `mutual` column is meaningless and
images > 945 are tiled. Speed numbers are unaffected. See ../NOTES.md (CORRECTION).

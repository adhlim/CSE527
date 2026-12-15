# Unified native speed benchmark (2026-12-05)

One source (`bench_all.cpp`), one loop structure, four arms (float_fused, int8_dot, byte8_L1, thermo_avx2), XFeat 64-D and SuperPoint 256-D.
Machine: Intel Core Ultra 7 155H, Windows, plugged in, Balanced (see `results_native/env.json`, `power_log.txt`), g++ 16.2 -O3 AVX2/FMA.

- `results_native/all_t{1,4,8}.csv`: raw output. Each file holds two appended runs (quick run K<=1000, then full run); `summarize.py` takes the full run as primary and keeps the quick run as `replicate_median_ms`.
- `results_native/summary.csv`: aggregated table used in report3 Table III.
- Checks in every run: byte L1 == scalar reference (K=1); thermometer MNN == byte L1 MNN for every K.
- Run-to-run (quick/full, K>=10): float 0.73-1.34 (median 0.98), int8 0.85-1.22, byte L1 0.86-1.15 (0.97), thermo 0.83-1.31.
- float/byte L1 speed-up, K>=100: XFeat 1.87-3.03 (medians 2.09-2.35 by thread count), SuperPoint 2.25-3.48 (medians 2.39-2.46).
- byte L1 vs int8 dot: 1.56-2.18; thermo vs byte L1: 1.07-1.50 slower; float vs int8: 1.15-1.68.
- Earlier XFeat numbers (3.1-4.1x) came from a different harness whose float kernel was slower (e.g. K=1000, 1 thread: 12.0 s there vs 3.5-4.9 s here) and are not used.
- FAISS: `run_faiss.ps1` (Windows, 1 thread) -> `results_native/faiss_945k.csv`, plus `k945_t1.csv` for my kernels on the same 945 images.

## FAISS on the same machine (1 thread, 945,000 distinct XFeat descriptors, 1000 queries)
FAISS 1.16.1 PyPI wheel (`results_native/faiss_945k.csv`, `faiss_945k.log`); my kernels from `k945_t1.csv` (bench_all, K=945, median of 5).
- FAISS Flat 10.75 s, BinaryFlat 3.68 s; mine float 3.12 s, byte L1 1.45 s, thermo 1.93 s (FAISS Flat / mine float = 3.45x: wheel build may not be tuned for this CPU).
- HNSW-Flat efS16 50 ms (correct NN 67.1), Binary HNSW 40 ms (63.7), IVF-Flat nprobe64 362 ms (67.0), IVFPQ32 nprobe64 368 ms (65.7).
- Accuracy columns equal the 2026-12-03 cloud run (hardware independent). 

## Exact MIH on the same machine (`mih_win.cpp`, `run_mih.ps1`, `results_native/mih.txt`, 1 thread, UTF-16 text)
Same kernels as bench_all; MIH exact result == brute force at every K (0 mismatches). Median of 3.
| images | float brute | byte L1 brute | MIH exact | candidates/query |
|---:|---:|---:|---:|---:|
| 10 | 32.5 ms | 15.7 ms | 13.4 s | 2.62% |
| 100 | 327 ms | 151 ms | 13.1 s | 2.42% |
| 945 | 2.75 s | 1.46 s | 14.2 s | 2.10% |
MIH is 9.7x slower than byte L1 brute force at 945 images. libgomp reports that thread affinity (OMP_PROC_BIND) is not supported in this toolchain, so threads are not pinned in any run.

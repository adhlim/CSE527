# dmatch: command-line C++ tool for the compact-code matcher (2026-12-10)

Answers the professor's feedback "run it in C++" for everything after the network: it reads descriptors, encodes them with the fixed COCO quantile edges and returns the exact mutual nearest neighbours of two images. XFeat itself (the network) still runs in PyTorch; the two programs exchange raw float32 files.

```
python extract_descriptors.py XFEAT_REPO img1.jpg a.f32          # PyTorch: N x 64 float32, L2-normalised
python extract_descriptors.py XFEAT_REPO img2.jpg b.f32
dmatch --edges xfeat_coco_8level_edges.f32 --dim 64 --a a.f32 --b b.f32 --mode byte --out matches.csv
```

- `--mode byte`: one byte per dimension (bin index), distance = L1 (AVX2 `sad_epu8`). `--mode thermo`: 7 bits per dimension (thermometer), distance = XOR + popcount. Both give the same distances (Hamming of the thermometer code = L1 on bins).
- Code of a value = number of edges strictly below it. Edge file: raw float32, edges x D (`export_edges.py` writes it from `fixed_quantile_edges.npz`; `xfeat_coco_8level_edges.f32` is the 8-level COCO file, 7 x 64). Any D and 1..15 edges per dimension work (256-D SuperPoint too).
- Exact matching, OpenMP over rows, ties go to the smallest index. Output `i,j,distance`. Timings printed to stderr are for convenience only; the speed numbers of the report come from `2026-12-06_unified_speed`.
- Build: `g++ -O3 -std=c++17 -mavx2 -mpopcnt -fopenmp dmatch.cpp -o dmatch` (without AVX2 it falls back to scalar code, which gives the same output).

## Check
`run_check.ps1` (Windows) builds `dmatch.exe` and runs `check.py`, which compares the output with a numpy reference (identical indices and distances) for byte and thermometer modes, 1 and all threads, on synthetic data (D = 40..256, 1..7 edges, many ties) and on XFeat descriptor pairs in `data/` (real photographs; the folder is not in git because the photos are personal). For 64-D it also compares with the float thermometer matcher of `real_photos.py` (same pairs). Results of the native run: `check_native.txt`.
Native Windows build (g++ from the project toolchain, AVX2 + OpenMP): all identical (check_native.txt). Linux (gcc 13, also without AVX2, with -Wall -Wextra): all identical.

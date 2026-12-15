"""Aggregate results_native/all_t{1,4,8}.csv. Each file holds two appended runs: blocks 0-1 = quick run (K<=1000), blocks 2-3 = full run.
Writes summary.csv (full run = primary; quick run = replicate where K<=1000) and prints speed-up statistics."""
import csv, statistics as st, sys
M = ('float_fused', 'int8_dot', 'byte8_L1', 'thermo_avx2')
R = {}
for T in (1, 4, 8):
    blk = -1
    for r in csv.reader(open(f'results_native/all_t{T}.csv', encoding='utf-8-sig')):
        if r[0] == 'D': blk += 1; continue
        R.setdefault((int(r[0]), int(r[1]), r[4], T), {})[blk // 2] = (float(r[8]), float(r[9]), float(r[10]), int(r[11]), int(r[6]), float(r[7]))
rows = []
for (D, K, m, T), v in sorted(R.items()):
    prim = v[max(v)]; rep = v[0] if len(v) > 1 else None
    rows.append([D, K, m, T, prim[4], prim[5], prim[0], prim[1], prim[2], prim[3], rep[0] if rep else ''])
with open('results_native/summary.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['D', 'images', 'method', 'threads', 'bytes_per_desc', 'db_MB', 'median_ms', 'min_ms', 'iqr_ms', 'mutual', 'replicate_median_ms']); w.writerows(rows)
def P(D, K, m, T): return R[(D, K, m, T)][max(R[(D, K, m, T)])][0]
for D in (64, 256):
    for T in (1, 4, 8):
        Ks = sorted({k[1] for k in R if k[0] == D and k[3] == T and k[1] >= 100})
        for a, b in (('float_fused', 'byte8_L1'), ('int8_dot', 'byte8_L1'), ('float_fused', 'thermo_avx2'), ('thermo_avx2', 'byte8_L1'), ('float_fused', 'int8_dot')):
            rs = [P(D, K, a, T) / P(D, K, b, T) for K in Ks]
            print(f'D={D} T={T} K>=100 {a}/{b}: min {min(rs):.2f} median {st.median(rs):.2f} max {max(rs):.2f}')
# run-to-run: ratio replicate/primary for cells in both runs
rr = {m: [] for m in M}
for (D, K, m, T), v in R.items():
    if len(v) > 1 and K >= 10: rr[m].append(v[0][0] / v[1][0])
for m in M: print(f'{m}: quick/full median ratio over K>=10 cells: min {min(rr[m]):.2f} median {st.median(rr[m]):.2f} max {max(rr[m]):.2f} n={len(rr[m])}')

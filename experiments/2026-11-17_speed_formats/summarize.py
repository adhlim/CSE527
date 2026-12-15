"""Merge per-size files of run_nn.py into summary.csv.  usage: python summarize.py OUT_DIR"""
import sys, glob
from pathlib import Path
import pandas as pd
OUT = Path(sys.argv[1])
df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(OUT / 'per_query_*.csv')))], ignore_index=True)
df.to_csv(OUT / 'per_query.csv', index=False)
s = df.groupby(['N', 'method']).agg(ms=('ms_median', 'median'), ns_per_distance=('ns_per_distance', 'median'),
                                    bytes=('db_bytes_per_desc', 'first')).reset_index()
base = s[s.method == 'float32_blas'].set_index('N').ms
s['speedup_vs_float32_blas'] = s.apply(lambda r: base[r.N] / r.ms, axis=1)
s.to_csv(OUT / 'summary.csv', index=False)
pd.set_option('display.width', 200)
print(s.pivot(index='method', columns='N', values='ms').round(2).to_string())
print(s.pivot(index='method', columns='N', values='speedup_vs_float32_blas').round(2).to_string())

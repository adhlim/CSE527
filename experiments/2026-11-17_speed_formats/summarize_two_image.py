"""Merge the chunks of run_two_image.py.  usage: python summarize_two_image.py OUT_DIR"""
import sys, glob
from pathlib import Path
import pandas as pd
OUT = Path(sys.argv[1])
df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(OUT / 'per_pair_*.csv')))], ignore_index=True)
assert df.groupby('method').pair_index.nunique().nunique() == 1
df.to_csv(OUT / 'per_pair.csv', index=False)
g = df.groupby('method')
s = pd.DataFrame(dict(bytes=g.descriptor_bytes.first(), pairs=g.pair_index.nunique(),
                      precision_3px=100 * g.correct_3px.sum() / g.mutual.sum(),
                      encode_ms=g.encode_ms.median(), match_ms=g.preencoded_matching_ms.median(), total_ms=g.total_ms.median(),
                      repeat_spread_median=g.total_repeat_max_over_min.median()))
fl = s.loc['float_blas_single_gemm']
s['speedup_total'] = fl.total_ms / s.total_ms; s['speedup_match_only'] = fl.match_ms / s.match_ms
# per-pair paired ratio (median over pairs of float_total / method_total on the same pair)
w = df.pivot(index='pair_index', columns='method', values='total_ms')
s['speedup_total_paired_median'] = (w['float_blas_single_gemm'].values[:, None] / w).median()
q = (w['float_blas_single_gemm'].values[:, None] / w).quantile([.1, .9]).T
s['paired_p10'] = q[0.1]; s['paired_p90'] = q[0.9]
s.to_csv(OUT / 'summary.csv')
pd.set_option('display.width', 250)
print(s.round(3).to_string())

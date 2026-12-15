"""report3 review: 16-byte scalar vs PCA on HPatches with rule and distance held fixed.
Paired bootstrap over the 580 pairs (pooled precision at 3 px, 10,000 resamples, seed 0).
usage: python hp_matched_bootstrap.py CSE527_ROOT"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
E = Path(sys.argv[1]) / 'experiments'
acc = pd.read_csv(E / '2026-11-08_accuracy_matrix/results/per_pair.csv.gz')
acc = acc[acc.dataset == 'HPatches']
dr = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(E / '2026-11-14_dim_reduction/results/per_pair_hpatches_*.csv.gz')))])
def scalar(rule, dist):
    s = acc[(acc.strategy == rule) & (acc.levels == 4) & (acc.distance == dist)]; return s.set_index('pair')[['mutual', 'correct_3px']]
def pca(rule, dist):
    s = dr[(dr.method == 'pca') & (dr.dims == 32) & (dr.levels == 16) & (dr.strategy == rule) & (dr.distance == dist)]; return s.set_index('pair')[['mutual', 'correct_3px']]
comps = [('PCA32x4 quantile recon - scalar 2bit quantile recon', pca('quantile', 'recon_cos'), scalar('quantile', 'recon_cos')),
         ('PCA32x4 quantile L2 - scalar 2bit quantile L2', pca('quantile', 'idx_L2'), scalar('quantile', 'idx_L2')),
         ('PCA32x4 percentile L2 - scalar 2bit quantile L2', pca('percentile', 'idx_L2'), scalar('quantile', 'idx_L2')),
         ('PCA32x4 percentile L2 - scalar 2bit percentile L2', pca('percentile', 'idx_L2'), scalar('percentile', 'idx_L2')),
         ('PCA32x4 quantile recon - scalar 2bit quantile L2 (Table II)', pca('quantile', 'recon_cos'), scalar('quantile', 'idx_L2'))]
rng = np.random.default_rng(0); rows = []
for name, a, b in comps:
    j = a.join(b, lsuffix='_a', rsuffix='_b', how='inner'); assert len(j) == 580, (name, len(j))
    m_a, c_a, m_b, c_b = (j[k].to_numpy(float) for k in ('mutual_a', 'correct_3px_a', 'mutual_b', 'correct_3px_b'))
    obs = 100 * (c_a.sum() / m_a.sum() - c_b.sum() / m_b.sum())
    idx = rng.integers(0, len(j), (10000, len(j)))
    bs = 100 * (c_a[idx].sum(1) / m_a[idx].sum(1) - c_b[idx].sum(1) / m_b[idx].sum(1))
    rows.append(dict(comparison=name, a=round(100 * c_a.sum() / m_a.sum(), 2), b=round(100 * c_b.sum() / m_b.sum(), 2), diff=round(obs, 2),
                     ci95_low=round(np.percentile(bs, 2.5), 2), ci95_high=round(np.percentile(bs, 97.5), 2)))
out = pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv(Path(__file__).parent / 'hp_matched_bootstrap.csv', index=False)

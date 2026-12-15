"""POST-HOC. After md_eval_extra.py: (1) C6/C9 re-run equal to the registered run? (2) paired bootstrap over pairs
for the matched comparisons C9-X1 (recon cosine fixed) and X2-C6 (index-L2 fixed), seed-mean AUC@10, 1000 resamples.
usage: python compare_extra.py results_extra ../2026-11-14_megadepth1500/results_colab"""
import csv, sys, numpy as np
sys.path.insert(0, '.')
from md_pose import error_auc
new, old = sys.argv[1], sys.argv[2]
def load(src, s, c):
    d = list(csv.DictReader(open(f'{src}/pairs_{s}_{c}.csv')))
    return np.array([[float(r[f'err_s{k}']) for k in range(5)] for r in d]), np.array([int(r['pair_id']) for r in d])
def auc(e, thr=10): return 100 * np.mean([error_auc(e[:, k], [thr])[f'auc@{thr}'] for k in range(e.shape[1])])
rng = np.random.default_rng(0); rows = []
for s in 'AB':
    E = {}
    for c in ('C6', 'C9', 'X1', 'X2'): E[c], pid = load(new, s, c)
    for c in ('C6', 'C9'):
        eo, _ = load(old, s, c); print(f'{s} {c}: re-run AUC@10 {auc(E[c]):.2f}, registered {auc(eo):.2f}, identical errors: {np.allclose(E[c], eo)}')
    for name, a, b in (('C9-X1 (PCA vs scalar, recon cosine)', 'C9', 'X1'), ('X2-C6 (PCA vs scalar, index-L2)', 'X2', 'C6'), ('C9-C6 (registered P6)', 'C9', 'C6')):
        obs = auc(E[a]) - auc(E[b]); n = len(E[a]); bs = []
        for _ in range(1000):
            i = rng.integers(0, n, n); bs.append(auc(E[a][i]) - auc(E[b][i]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        row = dict(setting=s, comparison=name, a=float(round(auc(E[a]), 2)), b=float(round(auc(E[b]), 2)), diff=float(round(obs, 2)), ci95_low=float(round(lo, 2)), ci95_high=float(round(hi, 2))); rows.append(row); print(row)
    for c in ('X1', 'X2'): print(s, c, {k: round(100 * np.mean([error_auc(E[c][:, j], [k])[f'auc@{k}'] for j in range(5)]), 2) for k in (5, 10, 20)})
with open(f'{new}/matched_bootstrap.csv', 'w', newline='') as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

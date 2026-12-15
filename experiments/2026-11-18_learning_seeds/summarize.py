"""Merge validation/per_pair_*.csv.gz, write summary.csv, bootstrap learned - calibration over HPatches sequences,
and write the report table paper/report/tab_learning.tex.   usage: python summarize.py"""
import glob
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(HERE / 'validation' / 'per_pair_*.csv.gz')))], ignore_index=True)
df = df.drop_duplicates(['dataset', 'pair', 'config', 'distance'])
s = df.groupby(['dataset', 'config', 'stage', 'seed', 'levels', 'dims', 'distance'], as_index=False)[['mutual', 'correct_3px']].sum()
s['precision_3px'] = 100 * s.correct_3px / s.mutual
s.to_csv(HERE / 'summary.csv', index=False)

# rows of the report table: (code, bytes, distance label, calibration reference config, its rule, learned stage, dims, levels, distance, step-3 stage)
# The calibration reference is the best of the calibration rules on HPatches for that code and distance.
ROWS = [
 ('64-D, 2 bit', 16, 'Hamming', 'calib:64D_quantile_L4', 'quantile', 'thresholds_l1', 64, 4, 'idx_L1', None),
 ('64-D, 2 bit', 16, 'index-L2', 'calib:64D_quantile_L4', 'quantile', 'thresholds_l2', 64, 4, 'idx_L2', None),
 ('64-D, 3 bit', 24, 'Hamming', 'calib:64D_quantile_L8', 'quantile', 'thresholds_l1', 64, 8, 'idx_L1', None),
 ('64-D, 3 bit', 24, 'index-L2', 'calib:64D_lloyd_L8', 'Lloyd--Max', 'thresholds_l2', 64, 8, 'idx_L2', None),
 ('64-D, 4 bit', 32, 'index-L2', 'calib:64D_percentile_L16', 'percentile', 'thresholds_l2', 64, 16, 'idx_L2', None),
 ('PCA 32-D, 4 bit', 16, 'index-L2', 'calib:pca32_percentile_L16', 'percentile', 'pca_thresholds', 32, 16, 'idx_L2', 'projection_thresholds'),
 ('PCA 32-D, 4 bit', 16, 'recon.\\ cos', 'calib:pca32_quantile_L16', 'quantile', 'pca_thresholds', 32, 16, 'recon_cos', 'projection_thresholds'),
 ('PCA 48-D, 4 bit', 24, 'index-L2', 'calib:pca48_percentile_L16', 'percentile', 'pca_thresholds', 48, 16, 'idx_L2', 'projection_thresholds'),
 ('PCA 48-D, 4 bit', 24, 'recon.\\ cos', 'calib:pca48_quantile_L16', 'quantile', 'pca_thresholds', 48, 16, 'recon_cos', 'projection_thresholds'),
]
hp = df[df.dataset == 'HPatches'].copy(); hp['seq'] = hp.pair.str.split('/').str[0]
seqs = np.array(sorted(hp.seq.unique())); rng = np.random.default_rng(1118); BOOT = rng.integers(0, len(seqs), (2000, len(seqs)))


def seq_counts(mask):   # (n_seq, 2): mutual, correct summed per sequence (mean over configs in mask = mean over seeds)
    g = hp[mask].groupby(['config', 'seq'])[['mutual', 'correct_3px']].sum().unstack('config')
    return g


def prec(d, cfgs, dist):
    x = s[(s.dataset == d) & s.config.isin(cfgs) & (s.distance == dist)].precision_3px
    return x.mean(), x.min(), x.max(), len(x)


def boot_diff(c_cal, c_learned, dist):   # paired bootstrap over sequences of mean-over-seeds learned precision minus calibration precision
    def mat(c):
        g = hp[(hp.config == c) & (hp.distance == dist)].groupby('seq')[['mutual', 'correct_3px']].sum().reindex(seqs).values
        return g
    A = mat(c_cal); Bs = [mat(c) for c in c_learned]
    def pr(M, idx): return 100 * M[idx, 1].sum(1) / M[idx, 0].sum(1)
    d = np.mean([pr(B, BOOT) for B in Bs], axis=0) - pr(A, BOOT)
    return np.percentile(d, [2.5, 97.5])


out = []; L = ['\\begin{tabular}{@{}lrllcc@{}}', '\\toprule',
               'Code & Bytes & Distance & Calibration (rule) & Thresholds & Projection +\\\\', ' & & & & learned & thresholds learned\\\\', '\\midrule']
prev = None
for label, nb, dn, cal, rule, st, dims, lv, dist, st3 in ROWS:
    sel = lambda stage: sorted(s[(s.stage == stage) & (s.dims == dims) & (s.levels == lv)].config.unique())
    c2 = sel(st); cells = []
    assert len(c2) == 3, (label, dn, c2)
    for d in ('HPatches', 'COCO_synthetic'):
        r = dict(row=label, bytes=nb, distance=dist, dataset=d, rule=rule, calibration=prec(d, [cal], dist)[0])
        m, lo, hi, n = prec(d, c2, dist); r.update(thr_mean=m, thr_min=lo, thr_max=hi, thr_n=n)
        if st3:
            c3 = sel(st3); assert len(c3) == 3
            m3, lo3, hi3, n3 = prec(d, c3, dist); r.update(proj_mean=m3, proj_min=lo3, proj_max=hi3, proj_n=n3)
        if d == 'HPatches':
            r['thr_minus_cal'] = r['thr_mean'] - r['calibration']; r['thr_minus_cal_ci'] = '%.2f..%.2f' % tuple(boot_diff(cal, c2, dist))
            if st3: r['proj_minus_cal'] = r['proj_mean'] - r['calibration']; r['proj_minus_cal_ci'] = '%.2f..%.2f' % tuple(boot_diff(cal, sel(st3), dist))
        out.append(r); cells.append(r)
    h, c = cells
    f2 = lambda a, b: '%.2f / %.2f' % (a, b)
    if prev is not None and (prev.startswith('64') != label.startswith('64')): L.append('\\midrule')
    prev = label
    L.append(' & '.join([label, str(nb), dn, f2(h['calibration'], c['calibration']) + ' (%s)' % rule, f2(h['thr_mean'], c['thr_mean']),
                         f2(h['proj_mean'], c['proj_mean']) if st3 else '---']) + '\\\\')
L += ['\\bottomrule', '\\end{tabular}']
res = pd.DataFrame(out); res.to_csv(HERE / 'table_learning.csv', index=False)
(HERE.parent.parent / 'paper' / 'report' / 'tab_learning.tex').write_text(
    '% generated by experiments/2026-11-18_learning_seeds/summarize.py -- do not edit by hand\n' + '\n'.join(L) + '\n')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(res.round(2).to_string())

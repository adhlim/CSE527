"""Evaluate the runs of this folder on the validation sets (COCO synthetic 192 pairs, HPatches 580 pairs) with the
exact evaluator used on 2026-11-14 (code rule count(x > edge), exact MNN, smallest index on ties; evaluation code
copied from eval_learned.py / eval_proj.py of the 2026-11-14 experiments). Calibration baselines are evaluated
with the same code: quantile edges (64-D), PCA + quantile and PCA + percentile (0.1-99.9 %, equal width) edges.
One call evaluates configs [START, END) of the list, because the desktop VM shell stops a command after 180 s.

usage: python eval_seeds.py CACHE_DIR ORIG_CODE_DIR thr|proj START END [REGEX]
       (configs [START, END) of the list after keeping only names that match REGEX)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
CACHE, ORIG, KIND, START, END = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
import re
REGEX = sys.argv[6] if len(sys.argv) > 6 else '.'
SLUG = re.sub(r'[^A-Za-z0-9]+', '_', REGEX).strip('_') or 'all'
sys.path.insert(0, ORIG); import features as f
CAL = np.load(CACHE / 'coco' / 'calibration.npy').astype(np.float32)
OUT = HERE / 'validation'; OUT.mkdir(exist_ok=True)


def codes(z, e):
    out = np.empty(z.shape, np.int64)
    for d in range(z.shape[1]): out[:, d] = np.searchsorted(e[d], z[:, d], side='left')
    return out


def table(z, e, L):
    c = codes(z, e); t = np.zeros((z.shape[1], L), np.float32)
    for d in range(z.shape[1]):
        n = np.bincount(c[:, d], minlength=L); s = np.bincount(c[:, d], weights=z[:, d], minlength=L)
        mids = np.concatenate([[e[d][0]], (e[d][:-1] + e[d][1:]) / 2, [e[d][-1]]]); t[d] = np.where(n > 0, s / np.maximum(n, 1), mids)
    return t


def mnn_from(D):
    r = D.argmin(1); c = D.argmin(0); i = np.flatnonzero(c[r] == np.arange(len(r))); return i, r[i]


def unit(x): return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


# config = (name, stage, seed, mean, W, edges, levels); 64-D runs use mean = 0, W = identity
CFG = []
I64, Z64 = np.eye(64, dtype=np.float32), np.zeros(64, np.float32)
if KIND == 'thr':
    for L in (4, 8, 16):
        CFG.append((f'calib:64D_quantile_L{L}', 'calibration', -1, Z64, I64, np.quantile(CAL, np.arange(1, L) / L, axis=0).T.astype(np.float32), L))
    EA = np.load(HERE.parent / '2026-11-08_scaling' / 'inputs' / 'edges_all.npz')   # edges of the accuracy matrix
    for rule, L in (('lloyd', 8), ('percentile', 16), ('lloyd', 16)):
        CFG.append((f'calib:64D_{rule}_L{L}', 'calibration', -1, Z64, I64, EA[f'{rule}_{L}'].astype(np.float32), L))
    for p in sorted(glob.glob(str(HERE / 'results_thresholds' / 'log_*.json'))):
        d = json.load(open(p)); z = np.load(HERE / 'results_thresholds' / f"edges_{d['tag']}.npz")
        CFG.append((f"learned:64D_{d['tag']}", f"thresholds_{d['variant']}", d['seed'], Z64, I64, z['best'].astype(np.float32), d['levels']))
else:
    seen = set()
    for p in sorted(glob.glob(str(HERE / 'results_projection' / 'log_*.json'))):
        d = json.load(open(p)); z = np.load(HERE / 'results_projection' / f"model_{d['tag']}.npz"); mean = z['mean']; L = d['levels']
        if (d['m'], L) not in seen:
            seen.add((d['m'], L)); W0 = z['W_init']; Z = (CAL - mean) @ W0
            CFG.append((f"calib:pca{d['m']}_quantile_L{L}", 'calibration', -1, mean, W0, z['edges_init'], L))
            lo, hi = np.percentile(Z, 0.1, axis=0), np.percentile(Z, 99.9, axis=0)
            pe = (lo[:, None] + (hi - lo)[:, None] * np.arange(1, L)[None] / L).astype(np.float32)
            CFG.append((f"calib:pca{d['m']}_percentile_L{L}", 'calibration', -1, mean, W0, pe, L))
        CFG.append((f"learned:{d['tag']}", 'pca_thresholds' if d['train'] == 'edges' else 'projection_thresholds', d['seed'], mean, z['W_best'], z['edges_best'], L))
CFG = [c for c in CFG if re.search(REGEX, c[0])]
print(len(CFG), 'configs:', [c[0] for c in CFG][START:END], flush=True)
CFG = CFG[START:END]
TAB = {c[0]: table((CAL - c[3]) @ c[4], c[5], c[6]) for c in CFG}
rows = []
for label, path in [('COCO_synthetic', CACHE / 'coco' / 'test_pairs.npz'), ('HPatches', CACHE / 'hpatches_cache' / 'hpatches_pairs.npz')]:
    for p in f.read_pair_cache(path):
        a, b = p['d1'].astype(np.float32), p['d2'].astype(np.float32)
        for name, stage, seed, mean, W, e, L in CFG:
            ca, cb = codes((a - mean) @ W, e), codes((b - mean) @ W, e); fa, fb = ca.astype(np.float32), cb.astype(np.float32)
            t = TAB[name]; ar = np.arange(W.shape[1])[None]
            dists = [('idx_L2', (fa * fa).sum(1)[:, None] + (fb * fb).sum(1)[None] - 2 * fa @ fb.T),
                     ('recon_cos', -(unit(t[ar, ca]) @ unit(t[ar, cb]).T))]
            if KIND == 'thr':
                ta = (fa[:, :, None] > np.arange(L - 1)).reshape(len(a), -1).astype(np.float32); tb = (fb[:, :, None] > np.arange(L - 1)).reshape(len(b), -1).astype(np.float32)
                dists.insert(0, ('idx_L1', ta @ (1 - tb).T + (1 - ta) @ tb.T))
            for dist, Dm in dists:
                i, j = mnn_from(Dm); err = np.linalg.norm(f.project(p['k1'][i], p['H']) - p['k2'][j], axis=1)
                rows.append(dict(dataset=label, pair=p['name'], config=name, stage=stage, seed=seed, levels=L, dims=W.shape[1],
                                 distance=dist, mutual=len(i), correct_3px=int((err < 3).sum())))
df = pd.DataFrame(rows); df.to_csv(OUT / f'per_pair_{KIND}_{SLUG}_{START:02d}_{END:02d}.csv.gz', index=False)
s = df.groupby(['dataset', 'config', 'distance'], as_index=False)[['mutual', 'correct_3px']].sum(); s['precision_3px'] = 100 * s.correct_3px / s.mutual
pd.set_option('display.width', 200)
print(s.pivot_table(index='config', columns=['dataset', 'distance'], values='precision_3px').round(2).to_string())

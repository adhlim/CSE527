"""2026-11-15 PQ fitted on ALL calibration descriptors (191,581) instead of the 65,536-point subset of 2026-11-14.
FIXED  : everything of ../2026-11-14_product_quantization/pq.py (PCA rotation + interleaving, K = 256, 25 Lloyd iterations,
         same seed, same encode / decode / distances, same validation pairs and metric).
CHANGED: number of k-means training points (65,536 -> 191,581).
usage: python pq_fullcal.py CACHE ORIG OUT fit M
       python pq_fullcal.py CACHE ORIG OUT hpatches|coco START END
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
CACHE, ORIG, OUT = map(Path, sys.argv[1:4]); MODE = sys.argv[4]
sys.path.insert(0, str(ORIG)); import features as f
OLD = np.load('../2026-11-14_product_quantization/results/codebooks_pca64.npz')
mean, V = OLD['pca64_mean'], OLD['pca64_V']; SEED = 20261114; ITERS = 25; K = 256; MS = [8, 16, 32]
def perm(M): return np.arange(64).reshape(64 // M, M).T.ravel()
def assign(x, c, step=32768):
    a = np.empty(len(x), np.int64); e = 0.0; cc = (c * c).sum(1)[None]
    for s in range(0, len(x), step):
        xs = x[s:s + step]; d = (xs * xs).sum(1)[:, None] - 2 * xs @ c.T + cc; a[s:s + step] = d.argmin(1); e += float(d.min(1).sum())
    return a, e / len(x)
def kmeans(x, rng):
    c = x[rng.choice(len(x), K, replace=False)].copy()
    for _ in range(ITERS):
        a, _ = assign(x, c); n = np.bincount(a, minlength=K)
        s = np.stack([np.bincount(a, weights=x[:, j], minlength=K) for j in range(x.shape[1])], 1)
        c = np.where((n == 0)[:, None], x[rng.choice(len(x), K, replace=False)], s / np.maximum(n, 1)[:, None]).astype(np.float32)
    return c, assign(x, c)[1]
if MODE == 'fit':
    M = int(sys.argv[5]); cal = np.load(CACHE / 'coco' / 'calibration.npy').astype(np.float32); t0 = time.time()
    z = ((cal - mean) @ V)[:, perm(M)]; ds = 64 // M; rng = np.random.default_rng(SEED); save = {}; mse = 0.0; mse_old = 0.0
    for s in range(M):
        x = np.ascontiguousarray(z[:, s * ds:(s + 1) * ds]); c, e = kmeans(x, rng); save[f'{M}_{s}'] = c; mse += e
        mse_old += assign(x, OLD[f'pca64_{M}_{K}_{s}'])[1]
    np.savez(OUT / f'codebooks_fullcal_M{M}.npz', **save)
    print(dict(M=M, n_train=len(cal), mse_per_dim_full=mse / 64, mse_per_dim_subset_books_on_all=mse_old / 64, seconds=round(time.time() - t0)))
    sys.exit()
START, END = int(sys.argv[5]), int(sys.argv[6])
NEW = {}
for M in MS: NEW.update(np.load(OUT / f'codebooks_fullcal_M{M}.npz'))
def unit(x): return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
def mnn_from(D):
    r = D.argmin(1); c = D.argmin(0); i = np.flatnonzero(c[r] == np.arange(len(r))); return i, r[i]
def enc(zz, books):
    ds = zz.shape[1] // len(books); out = []
    for s, c in enumerate(books):
        x = zz[:, s * ds:(s + 1) * ds]; out.append(c[((x * x).sum(1)[:, None] - 2 * x @ c.T + (c * c).sum(1)[None]).argmin(1)])
    return np.concatenate(out, 1)
path = {'coco': CACHE / 'coco' / 'test_pairs.npz', 'hpatches': CACHE / 'hpatches_cache' / 'hpatches_pairs.npz'}[MODE]
rows = []; t0 = time.time()
for p in f.read_pair_cache(path)[START:END]:
    a = np.ascontiguousarray(p['d1'], np.float32); b = np.ascontiguousarray(p['d2'], np.float32)
    for M in MS:
        pm = perm(M); inv = np.argsort(pm); za, zb = ((a - mean) @ V)[:, pm], ((b - mean) @ V)[:, pm]
        for tag, books in (('subset65536', [OLD[f'pca64_{M}_{K}_{s}'] for s in range(M)]), ('all191581', [NEW[f'{M}_{s}'] for s in range(M)])):
            xa, xb = enc(za, books)[:, inv] @ V.T + mean, enc(zb, books)[:, inv] @ V.T + mean
            for dist, D in (('sdc_l2', (xa * xa).sum(1)[:, None] - 2 * xa @ xb.T + (xb * xb).sum(1)[None]), ('sdc_cos', -(unit(xa) @ unit(xb).T))):
                i, j = mnn_from(D); err = np.linalg.norm(f.project(p['k1'][i], p['H']) - p['k2'][j], axis=1)
                rows.append(dict(dataset=MODE, pair=p['name'], M=M, fit=tag, distance=dist, mutual=len(i), correct_3px=int((err < 3).sum())))
pd.DataFrame(rows).to_csv(OUT / f'pq_fullcal_{MODE}_{START:04d}.csv.gz', index=False); print('done', MODE, START, round(time.time() - t0), 's')

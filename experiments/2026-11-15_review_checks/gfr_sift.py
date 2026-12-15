"""2026-11-15 GFR vs PCA on SIFT (the GFR paper reports gains over PCA on SIFT; on XFeat we found none).
gfr() and pca() are taken unchanged from ../2026-11-14_dim_reduction/fit_projections.py.
FIXED  : SIFT cache (L2-normalised SIFT, 128-D), calibration = SIFT descriptors of the 192 COCO calibration images,
         HPatches validation pairs, exact MNN, 3 px. Reduced float descriptors L2-normalised, cosine.
CHANGED: projection (PCA / GFR degree 2), m in {16, 32}.
usage: python gfr_sift.py SIFT_CACHE ORIG fit | python gfr_sift.py SIFT_CACHE ORIG eval START END STEP
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import ast, sys, json, time, numpy as np, pandas as pd
from pathlib import Path
SC, ORIG, MODE = Path(sys.argv[1]), sys.argv[2], sys.argv[3]; sys.path.insert(0, ORIG); import features as f
def prep(u8):
    x = u8.astype(np.float32); return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
def unit(x): return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
if MODE == 'fit':
    ns = {'np': np}
    for node in ast.parse(open('../2026-11-14_dim_reduction/fit_projections.py').read()).body:
        if isinstance(node, ast.FunctionDef) and node.name in ('gfr', '_proj', 'pca'): exec(compile(ast.Module([node], []), 'fit_projections.py', 'exec'), ns)
    cal = prep(np.load(SC / 'calibration_u8.npy')).astype(np.float64); mean = cal.mean(0); X = cal - mean; t0 = time.time()
    Vp, wp = ns['pca'](X); Vg, resid, nfun, dropped = ns['gfr'](X, 32, degree=2)
    info = dict(n=len(X), seconds=round(time.time() - t0), functions=int(nfun), dropped=int(dropped),
                residual_before_step={j: dict(gfr=float(resid[j] / wp.sum()), pca=float(wp[j:].sum() / wp.sum())) for j in (8, 16, 24, 31)},
                principal_angle_deg_max={m: float(np.degrees(np.arccos(np.clip(np.linalg.svd(Vg[:, :m].T @ Vp[:, :m], compute_uv=False).min(), -1, 1)))) for m in (16, 32)})
    np.savez('results/sift_projections.npz', mean=mean.astype(np.float32), pca=Vp[:, :32].astype(np.float32), gfr=Vg.astype(np.float32))
    print(json.dumps(info, indent=1)); open('results/gfr_sift_fit.json', 'w').write(json.dumps(info, indent=1)); sys.exit()
START, END, STEP = map(int, sys.argv[4:7]); P = np.load('results/sift_projections.npz'); z_ = np.load(SC / 'hpatches_pairs.npz'); rows = []
def mnn_from(D):
    r = D.argmin(1); c = D.argmin(0); i = np.flatnonzero(c[r] == np.arange(len(r))); return i, r[i]
for pi in range(int(z_['count']))[START:END:STEP]:
    p = {k: z_[f'{pi}_{k}'] for k in ('d1', 'd2', 'k1', 'k2', 'H')}; name = str(z_[f'{pi}_name']); a, b = prep(p['d1']), prep(p['d2'])
    for meth in ('pca', 'gfr'):
        for m in (16, 32):
            za, zb = unit((a - P['mean']) @ P[meth][:, :m]), unit((b - P['mean']) @ P[meth][:, :m]); i, j = mnn_from(-(za @ zb.T))
            err = np.linalg.norm(f.project(p['k1'][i], p['H']) - p['k2'][j], axis=1)
            rows.append(dict(pair=name, method=meth, m=m, mutual=len(i), correct_3px=int((err < 3).sum())))
pd.DataFrame(rows).to_csv(f'results/gfr_sift_eval_{START:04d}.csv.gz', index=False); print('done', START)

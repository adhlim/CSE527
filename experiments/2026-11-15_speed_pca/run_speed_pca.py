"""2026-11-15 two-image matching speed of the PCA-based codes (NumPy/BLAS level) and XFeat extraction time.

FIXED  : frozen_configs.npz of the MegaDepth pre-registration (sha256 8666ae9e...), 42 HPatches validation pairs
         (every 14th pair of the 2026-10-14 cache), exact MNN with the smallest index on ties, 2 threads,
         3 warm-ups + 9 repeats per pair and method, method order rotated per pair, median times.
CHANGED: representation.
  float_blas        256 B  one GEMM on 64-D float (the baseline of 2026-11-08_fair_speed, re-measured here)
  pca32_float       128 B  C14: project to 32-D, normalise, one GEMM
  scalar4bit_L2      32 B  C2 : 64-D, 16 levels, packed 2 codes/byte; match = unpack + GEMM on codes (exact in float32)
  pca32_4bit_recon   16 B  C9 : project, 16 levels, packed; match = unpack + table look-up + normalise + GEMM (32-D)
  lproj32_4bit_L2    16 B  C13: learned projection, 16 levels, packed; match = unpack + GEMM on codes (32-D)
encode_ms = both images from float descriptors to the stored form; match_ms = MNN from the stored form;
total_ms = encode + match. All arms are NumPy; none uses the C++ AVX2 kernels of 2026-11-08, so these ratios are
comparable with each other and with float_blas, not with the C++ rows of the earlier table.
Every pair: the MNN of each arm must equal md_configs.match (the function used for accuracy).
Optional (needs torch + the XFeat repository): extraction time per image (max side 640, top-k 1000) and a check
whether XFeat returns keypoints in non-increasing score order.

usage: python run_speed_pca.py PAIRS.npz FROZEN.npz OUT_DIR [XFEAT_REPO]
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'; os.environ['OPENBLAS_NUM_THREADS'] = '2'; os.environ['MKL_NUM_THREADS'] = '2'
import sys, time, json, platform
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent / 'inputs')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import md_configs as C
PAIRS, FROZEN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path(sys.argv[4]) if len(sys.argv) > 4 else None
P = C.load(FROZEN); WARMUP, REPEATS = 3, 9
mean = P['mean']; W = np.ascontiguousarray(P['W_pca32']); E9 = P['e_pca32_16']; T9 = P['t_pca32_16']
E2 = P['e_percentile_16']; Wl = np.ascontiguousarray(P['lp_W']); ml = P['lp_mean']; El = P['lp_edges']
AR32 = np.arange(32)[None]

def unit(x): return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
def mnn(D):
    r = D.argmin(1); c = D.argmin(0); i = np.flatnonzero(c[r] == np.arange(len(r))); return i, r[i]
def l2(a, b): return (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
def codes(z, e): return (z[:, :, None] > e[None]).sum(-1).astype(np.uint8)          # count of z > edge
def pack(c): return (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)                # 2 codes per byte
def unpack(b):
    c = np.empty((b.shape[0], 2 * b.shape[1]), np.uint8); c[:, 0::2] = b & 15; c[:, 1::2] = b >> 4; return c

METHODS = {
 'float_blas':       (256, lambda a, b: (a, b),                                       lambda s: mnn(-(s[0] @ s[1].T)), 'C0'),
 'pca32_float':      (128, lambda a, b: (unit((a - mean) @ W), unit((b - mean) @ W)), lambda s: mnn(-(s[0] @ s[1].T)), 'C14'),
 'scalar4bit_L2':    (32,  lambda a, b: (pack(codes(a, E2)), pack(codes(b, E2))),
                           lambda s: mnn(l2(unpack(s[0]).astype(np.float32), unpack(s[1]).astype(np.float32))), 'C2'),
 'pca32_4bit_recon': (16,  lambda a, b: (pack(codes((a - mean) @ W, E9)), pack(codes((b - mean) @ W, E9))),
                           lambda s: mnn(-(unit(T9[AR32, unpack(s[0])]) @ unit(T9[AR32, unpack(s[1])]).T)), 'C9'),
 'lproj32_4bit_L2':  (16,  lambda a, b: (pack(codes((a - ml) @ Wl, El)), pack(codes((b - ml) @ Wl, El))),
                           lambda s: mnn(l2(unpack(s[0]).astype(np.float32), unpack(s[1]).astype(np.float32))), 'C13'),
}
def median_ms(fn):
    for _ in range(WARMUP): fn()
    t = []
    for _ in range(REPEATS):
        t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))

z = np.load(PAIRS); rows = []; names = list(METHODS); t_start = time.time()
for ix in range(int(z['count'])):
    a = np.ascontiguousarray(z[f'{ix}_d1'], np.float32); b = np.ascontiguousarray(z[f'{ix}_d2'], np.float32); name = str(z[f'{ix}_name'])
    order = names[ix % len(names):] + names[:ix % len(names)]
    for m in order:
        nbytes, enc, match, cid = METHODS[m]; s = enc(a, b); i, j = match(s)
        assert s[0].shape[1] * s[0].itemsize == nbytes, (m, s[0].shape, s[0].dtype)   # stored size is what we claim
        ri, rj = C.match(cid, P, a, b); assert np.array_equal(i, ri) and np.array_equal(j, rj), f'{m} differs from md_configs {cid} on {name}'
        rows.append(dict(pair=name, method=m, bytes=nbytes, n=len(a), m=len(b), mutual=len(i), encode_ms=median_ms(lambda: enc(a, b)),
                         match_ms=median_ms(lambda: match(s)), total_ms=median_ms(lambda: match(enc(a, b)))))
    if ix % 10 == 0: print(ix + 1, int(z['count']), round(time.time() - t_start), 's', flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / 'per_pair.csv', index=False)
S = df.groupby('method', sort=False).agg(bytes=('bytes', 'first'), encode_ms=('encode_ms', 'median'), match_ms=('match_ms', 'median'), total_ms=('total_ms', 'median')).reset_index()
base = S.set_index('method').loc['float_blas']
S['speedup_total_vs_float'] = base.total_ms / S.total_ms; S['speedup_match_vs_float'] = base.match_ms / S.match_ms
piv = df.pivot(index='pair', columns='method', values='total_ms')          # per-pair ratios: spread across pairs
for m in names: S.loc[S.method == m, ['ratio_q25', 'ratio_q75']] = np.percentile(piv['float_blas'] / piv[m], [25, 75])
S.to_csv(OUT / 'summary.csv', index=False)

ext = {}
if REPO is not None:
    try:
        import torch, cv2
        torch.set_num_threads(2); sys.path.insert(0, str(REPO)); from modules.xfeat import XFeat
        model = XFeat(top_k=1000); times = []; mono = []; n_kp = []
        for img in sorted((REPO / 'assets').glob('*.png'))[:2]:
            im = cv2.imread(str(img)); h, w = im.shape[:2]; sc = 640 / max(h, w); im = cv2.resize(im, (int(w * sc) // 32 * 32, int(h * sc) // 32 * 32))
            t = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1)[None].float() / 255.
            with torch.inference_mode():
                for _ in range(3): out = model.detectAndCompute(t, top_k=1000)[0]
                for _ in range(15):
                    t0 = time.perf_counter(); out = model.detectAndCompute(t, top_k=1000)[0]; times.append((time.perf_counter() - t0) * 1e3)
            sc_ = out['scores'].cpu().numpy(); mono.append(bool((np.diff(sc_) <= 1e-7).all())); n_kp.append(int(len(sc_)))
        ext = dict(extraction_ms_per_image_median=float(np.median(times)), extraction_ms_q25_q75=[float(x) for x in np.percentile(times, [25, 75])],
                   images=2, keypoints=n_kp, scores_non_increasing=mono, torch=torch.__version__)
    except Exception as e:
        ext = dict(extraction_error=repr(e))
def cpu():
    try: return next(l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
    except Exception: return platform.processor()
env = dict(date=time.strftime('%Y-%m-%d %H:%M:%S'), cpu=cpu(), cpus=os.cpu_count(), platform=platform.platform(), numpy=np.__version__, threads=2,
           warmup=WARMUP, repeats=REPEATS, pairs=int(z['count']), verified='MNN of every arm equals md_configs.match on every pair', **ext)
(OUT / 'environment.json').write_text(json.dumps(env, indent=1))
pd.set_option('display.width', 200); print(S.round(3).to_string(index=False)); print(json.dumps(ext, indent=1))
if 'extraction_ms_per_image_median' in ext:
    e2 = 2 * ext['extraction_ms_per_image_median']
    for _, r in S.iterrows(): print(f"{r.method:18s} end-to-end (2 extractions + total): {e2 + r.total_ms:8.1f} ms   matching share {100 * r.total_ms / (e2 + r.total_ms):5.1f} %")

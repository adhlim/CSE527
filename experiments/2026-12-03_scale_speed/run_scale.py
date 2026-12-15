"""2026-12-03 scale-up matching speed: one query image (<=1000 XFeat descriptors) vs a database of K images.
Real XFeat descriptors from the regenerated 2026-10-14 cache; beyond the number of real images the database is
TILED (speed only; marked tiled=1). Exact MNN, same kernels as 2026-11-08_fair_speed. Diagnostic only.
usage: python run_scale.py OUT.csv THREADS [max_images]
"""
import os, sys, time, json, platform, subprocess
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments' / '2026-11-08_fair_speed'))
import speed_kernels as sk

OUT, THREADS = Path(sys.argv[1]), int(sys.argv[2])
MAX_IMAGES = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
BINS = 8
KS = [int(x) for x in os.environ.get('KS', '1,10,100,1000,2000,5000,10000').split(',')]
REPS = int(os.environ.get('REPS', '0')); WARM = int(os.environ.get('WARM', '1'))
FLOAT_MAX_BYTES = 1.4e9          # skip float arm above this (VM RAM guard)
edges = np.ascontiguousarray(np.load(ROOT / 'experiments/2026-11-08_fair_speed/inputs/fixed_quantile_edges.npz')[f'bins_{BINS}'], np.float32)
et = np.ascontiguousarray(edges.T)
calib = np.load(ROOT / 'data/2026-10-14_regen_cache/coco/calibration.npy')
INV = np.float32(1.0 / (float(np.abs(calib).max()) / 127.0))
K = sk.Kernels(THREADS)

def load_real():
    imgs = []
    for f in ['coco/test_pairs.npz', 'hpatches_cache/hpatches_pairs.npz']:
        z = np.load(ROOT / 'data/2026-10-14_regen_cache' / f, allow_pickle=True)
        n = len([k for k in z.files if k.endswith('_d1')])
        for i in range(n):
            imgs.append(z[f'{i}_d1']); imgs.append(z[f'{i}_d2'])
    return [np.ascontiguousarray(x, np.float32) for x in imgs if len(x) == 1000]

real = load_real(); R = len(real)
print(f'real images with 1000 descriptors: {R}', flush=True)
query = real[0]
pool = np.concatenate(real[1:], axis=0)      # real database pool (excludes the query image)
NREAL = len(pool) // 1000

poolb = K.encode_bins(pool, et, BINS); pool8 = K.encode_int8(pool, INV)
def tile_to(a, m):
    return a[:m] if m <= len(a) else np.ascontiguousarray(np.tile(a, (-(-m // len(a)), 1))[:m])
def build_db(k):
    m = k * 1000; tiled = int(k > NREAL)
    db = tile_to(pool, m) if m * 256 <= FLOAT_MAX_BYTES else None
    return db, tile_to(poolb, m), tile_to(pool8, m), tiled, m

def bench(fn, reps):
    [fn() for _ in range(WARM)]; v = []
    for _ in range(reps):
        s = time.perf_counter(); fn(); v.append(1000 * (time.perf_counter() - s))
    v = np.array(v); return float(np.median(v)), float(v.min()), float(np.percentile(v, 75) - np.percentile(v, 25))

rows = []
qb = K.encode_bins(query, et, BINS); q8 = K.encode_int8(query, INV)
for k in KS:
    if k > MAX_IMAGES: break
    db, dbb, db8, tiled, m = build_db(k)
    reps = REPS or (7 if k <= 100 else (5 if k <= 1000 else 3))
    arms = {'byte8_L1': (lambda: K.mnn('l1', qb, dbb), dbb.nbytes),
            'byte8_L2': (lambda: K.mnn('l2', qb, dbb), dbb.nbytes),
            'int8_dot': (lambda: K.mnn('dot8', q8, db8), db8.nbytes)}
    if db is not None: arms = {'float_cpp_fused': (lambda: K.mnn('float', query, db), db.nbytes), **arms}
    if k == 1:   # exact verification against NumPy integer references
        i, j = K.mnn('l1', qb, dbb); ri, rj = sk.ref_mnn_min(sk.ref_dist('l1', qb, dbb)); assert (i == ri).all() and (j == rj).all()
    ONLY = os.environ.get('ARMS'); arms = {a: v for a, v in arms.items() if not ONLY or a in ONLY.split(',')}
    for name, (fn, nb) in arms.items():
        med, mn, iqr = bench(fn, reps); n_match = len(fn()[0])
        rows.append(dict(images=k, db_descriptors=m, tiled=tiled, method=name, threads=THREADS, db_MB=round(nb / 1e6, 1),
                         median_ms=round(med, 2), min_ms=round(mn, 2), iqr_ms=round(iqr, 2), mutual=n_match))
        print(rows[-1], flush=True)
    del db, dbb, db8
import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(OUT, mode='a', header=not OUT.exists() or OUT.stat().st_size == 0, index=False)
env = dict(cpu=[l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0], logical_cpus=os.cpu_count(),
           virt=subprocess.run(['systemd-detect-virt'], capture_output=True, text=True).stdout.strip(), platform=platform.platform(),
           numpy=np.__version__, threads=THREADS, kernel_sha256=K.source_sha256, real_images=R, bins=BINS)
Path(str(OUT).replace('.csv', '_env.json')).write_text(json.dumps(env, indent=1))

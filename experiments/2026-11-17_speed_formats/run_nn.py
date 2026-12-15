"""2026-11-17 speed of the storage formats chosen for the report: exact 1-NN search time (speed only).

Same protocol, data, kernels and float baseline as 2026-11-08_scaling (kernels are imported from there, unchanged).
FIXED  : queries = XFeat descriptors of 3 COCO test source images (1000 each); database = HPatches XFeat
         descriptors, first N; 2 threads; exact 1-NN, smallest index on ties; database encoding offline (not timed).
CHANGED: storage format. New arms: thermometer with 4 levels (3 planes, 24 B) and 16 levels (15 planes, 120 B).
         Re-measured in the same session for comparison: float32, int8 dot, packed 4-bit L2, thermometer 8 levels.
Edges  : thermometer 4 / 16 levels = quantile_4 / quantile_16 of the accuracy matrix; 8 levels = 2026-10-14 quantile;
         packed 4 bit = percentile_16 (as in 2026-11-08_scaling).

usage: python run_nn.py CACHE_DIR OUT_DIR N [N ...]   (one database size per call fits the 180 s limit of the
       desktop VM shell; summarize.py merges the per-size files)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import sys, json, time, platform, subprocess
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
SCAL = HERE.parent / '2026-11-08_scaling'
CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
INPUTS = SCAL / 'inputs'
sys.path.insert(0, str(INPUTS / 'orig_code')); sys.path.insert(0, str(SCAL))
import features as f
import scale_kernels as sk

OUT.mkdir(parents=True, exist_ok=True)
SIZES = [int(a) for a in sys.argv[3:]] or [65536, 262144, 524288]
K = sk.ScaleKernels(2)
E = np.load(INPUTS / 'edges_all.npz')
q4, q16, p16 = E['quantile_4'], E['quantile_16'], E['percentile_16']
q8 = np.load(INPUTS / 'fixed_quantile_edges.npz')['bins_8']
cal = np.load(CACHE / 'coco' / 'calibration.npy')
INV = np.float32(127.0 / float(np.abs(cal).max()))

hp = f.read_pair_cache(CACHE / 'hpatches_cache' / 'hpatches_pairs.npz')
seen, chunks = set(), []
for p in hp:
    scene = p['name'].split('/')[0]
    if scene not in seen: seen.add(scene); chunks.append(p['d1'])
    chunks.append(p['d2'])
DB_ALL = np.ascontiguousarray(np.concatenate(chunks), np.float32)
coco = f.read_pair_cache(CACHE / 'coco' / 'test_pairs.npz')
QUERIES = [np.ascontiguousarray(coco[k]['d1'], np.float32) for k in (0, 3, 6)]
assert DB_ALL.shape[0] >= SIZES[-1], DB_ALL.shape
print('database pool', DB_ALL.shape, 'queries', [len(q) for q in QUERIES], flush=True)


def float_nn(q, db, block=16384):
    best = np.full(len(q), -np.inf, np.float32); arg = np.zeros(len(q), np.int64)
    for s in range(0, len(db), block):
        S = q @ db[s:s + block].T; j = S.argmax(1); v = S[np.arange(len(q)), j]
        upd = v > best; best[upd] = v[upd]; arg[upd] = j[upd] + s
    return arg


def thermo(edges, planes):
    qenc = lambda x: np.ascontiguousarray(sk.thermo_aos(sk.codes(x, edges), planes))
    denc = lambda x: np.ascontiguousarray(sk.thermo_aos(sk.codes(x, edges), planes).T)
    return qenc, denc, (lambda q, d: K.nn('thermo', q, d, planes=planes))


# name -> (bytes, query encoder, database encoder, search, edges used for the NumPy reference, kind)
METHODS = {'float32_blas': (256, lambda x: x, lambda x: x, lambda q, d: float_nn(q, d), None, 'float'),
           'int8_dot': (64, lambda x: sk.int8_codes(x, INV), lambda x: sk.int8_codes(x, INV), lambda q, d: K.nn('dot8', q, d), None, 'dot8'),
           'packed4bit_L2': (32, lambda x: sk.pack4(sk.codes(x, p16)), lambda x: sk.pack4(sk.codes(x, p16)), lambda q, d: K.nn('n4', q, d), p16, 'L2')}
for name, edges, planes in (('thermo2bit_L1', q4, 3), ('thermo3bit_L1', q8, 7), ('thermo4bit_L1', q16, 15)):
    qe, de, se = thermo(edges, planes)
    METHODS[name] = (planes * 8, qe, de, se, edges, 'L1')


def reference(kind, edges, q, db):
    if kind == 'float': return (q @ db.T).argmax(1)
    if kind == 'dot8':
        return sk.ref_nn(-(sk.int8_codes(q, INV).astype(np.int64) @ sk.int8_codes(db, INV).astype(np.int64).T))
    a, b = sk.codes(q, edges).astype(np.int64), sk.codes(db, edges).astype(np.int64)
    D = np.abs(a[:, None] - b[None]).sum(2) if kind == 'L1' else ((a[:, None] - b[None]) ** 2).sum(2)
    return sk.ref_nn(D)


def verify():
    rng = np.random.default_rng(1117)
    q = QUERIES[0][:70]
    for db in (DB_ALL[rng.choice(len(DB_ALL), 5003, replace=False)], DB_ALL[:1], DB_ALL[:3], DB_ALL[:4097]):
        for name, (_, qe, de, search, edges, kind) in METHODS.items():
            got = np.asarray(search(qe(q), de(db)))
            assert np.array_equal(got, reference(kind, edges, q, db)), (name, len(db))
    print('exact verification passed', flush=True)


verify()


def timed(fn, n_rep):
    fn(); v = []
    for _ in range(n_rep):
        s = time.perf_counter(); fn(); v.append(1000 * (time.perf_counter() - s))
    return float(np.median(v)), v


rows = []
for N in SIZES:
    db = DB_ALL[:N]
    reps = 5 if N <= 65536 else 3
    enc = {name: m[2](db) for name, m in METHODS.items()}
    names = list(METHODS)
    for qi, q in enumerate(QUERIES):
        order = names[qi % len(names):] + names[:qi % len(names)]
        for name in order:
            nbytes, qe_f, _, search, _, _ = METHODS[name]
            qe = qe_f(q); de = enc[name]
            med, allv = timed(lambda: search(qe, de), reps)
            rows.append(dict(N=N, query=qi, method=name, db_bytes_per_desc=nbytes, ms_median=med,
                             ms_all=json.dumps([round(x, 3) for x in allv]), ns_per_distance=1e6 * med / (len(q) * N)))
    print('N', N, 'done', flush=True)

TAG = '_'.join(str(n) for n in SIZES)
df = pd.DataFrame(rows); df.to_csv(OUT / f'per_query_{TAG}.csv', index=False)


def sh(cmd):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
    except Exception: return ''


(OUT / f'environment_{TAG}.json').write_text(json.dumps(dict(
    date='2026-11-17', platform=platform.platform(), numpy=np.__version__, threads=2, sizes=SIZES,
    lscpu=sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|cache|MHz'"), loadavg=sh('cat /proc/loadavg').strip(),
    kernel_source_sha256=K.source_sha256, task='exact 1-NN', repeats='5 (N=65,536), 3 (larger); 1 warmup; median per query, then median over 3 queries',
    edges=dict(thermo2bit='quantile_4', thermo3bit='2026-10-14 quantile 8 levels', thermo4bit='quantile_16', packed4bit='percentile_16'),
    int8_scale=float(1 / INV)), indent=2))
print(df.groupby('method').ms_median.median().round(2).to_string())

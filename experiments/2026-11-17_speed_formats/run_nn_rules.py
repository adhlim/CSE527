"""2026-11-17 speed by threshold rule: exact 1-NN search time for every (format, rule) of the report's accuracy table.

Same protocol, data and float baseline as run_nn.py / 2026-11-08_scaling (kernels imported unchanged). Speed only.
Formats x distances with an optimized kernel:
  thermometer 2/3/4 bit : Hamming (= index-L1)                       [existing kernel, 3/7/15 planes]
  packed 4 bit          : index-L1 [NEW kernel], index-L2            [existing kernel]
  packed 8 bit          : index-L1 [existing byte kernel], index-L2  [NEW kernel: 16-bit widening, valid to 256 levels]
Not timed: index-L2 / reconstruction cosine on thermometer bits and reconstruction cosine on packed codes
(no kernel: they need a decode to the index or to float first).
Edges: the six rules of the accuracy matrix (inputs/edges_all.npz of 2026-11-08_scaling) at 4, 8, 16 and 256 levels.

usage: python run_nn_rules.py CACHE_DIR OUT_DIR N GROUP      GROUP in thermo | thermo2 | thermo3 | thermo4 | packed4 | packed8  (one per call:
       the desktop VM shell stops a command after 180 s). summarize_rules.py merges the files.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import sys, json, time, ctypes, hashlib, platform, subprocess, tempfile
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
SCAL = HERE.parent / '2026-11-08_scaling'
CACHE, OUT, N, GROUP = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
INPUTS = SCAL / 'inputs'
sys.path.insert(0, str(INPUTS / 'orig_code')); sys.path.insert(0, str(SCAL))
import features as f
import scale_kernels as sk

OUT.mkdir(parents=True, exist_ok=True)
K = sk.ScaleKernels(2)
EXTRA = r'''
__attribute__((target("avx2"))) static inline int hsum64x(__m256i v){
 __m128i s=_mm_add_epi64(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1)); return (int)(_mm_cvtsi128_si64(s)+_mm_extract_epi64(s,1));}
__attribute__((target("avx2"))) static inline __m256i absx(__m256i x,__m256i y){return _mm256_sub_epi8(_mm256_max_epu8(x,y),_mm256_min_epu8(x,y));}
/* packed 4-bit L1: byte k = dim 2k (low nibble) | dim 2k+1 (high nibble); per-byte sum of two nibble differences <= 30 */
__attribute__((target("avx2"))) static inline __m256i n4l1_lanes(__m256i alo,__m256i ahi,const uint8_t*b){
 __m256i x=_mm256_loadu_si256((const __m256i*)b),mk=_mm256_set1_epi8(15);
 __m256i dl=absx(alo,_mm256_and_si256(x,mk)),dh=absx(ahi,_mm256_and_si256(_mm256_srli_epi16(x,4),mk));
 return _mm256_sad_epu8(_mm256_add_epi8(dl,dh),_mm256_setzero_si256());}
__attribute__((target("avx2"))) static inline int d_n4l1(const uint8_t*a,const uint8_t*b){
 __m256i x=_mm256_loadu_si256((const __m256i*)a),mk=_mm256_set1_epi8(15);
 return hsum64x(n4l1_lanes(_mm256_and_si256(x,mk),_mm256_and_si256(_mm256_srli_epi16(x,4),mk),b));}
__attribute__((target("avx2"))) static inline void d4_n4l1(const uint8_t*a,const uint8_t*b,int*v){
 __m256i x=_mm256_loadu_si256((const __m256i*)a),mk=_mm256_set1_epi8(15);
 __m256i lo=_mm256_and_si256(x,mk),hi=_mm256_and_si256(_mm256_srli_epi16(x,4),mk);
 for(int l=0;l<4;l++)v[l]=hsum64x(n4l1_lanes(lo,hi,b+(size_t)l*32));}
extern "C" void nn_n4l1(const uint8_t*a,const uint8_t*b,int n,int m,int t,int*o){nn_rows(n,m,t,[&](int i,int j){return d_n4l1(a+(size_t)i*32,b+(size_t)j*32);},[&](int i,int j,int*v){d4_n4l1(a+(size_t)i*32,b+(size_t)j*32,v);},o);}
/* byte L2 for up to 256 levels: |d| <= 255 widened to 16 bit, madd gives 32-bit lane sums */
__attribute__((target("avx2"))) static inline __m256i l2w_half(__m256i a,const uint8_t*b){
 __m256i d=absx(a,_mm256_loadu_si256((const __m256i*)b)),z=_mm256_setzero_si256();
 __m256i lo=_mm256_unpacklo_epi8(d,z),hi=_mm256_unpackhi_epi8(d,z);
 return _mm256_add_epi32(_mm256_madd_epi16(lo,lo),_mm256_madd_epi16(hi,hi));}
__attribute__((target("avx2"))) static inline int l2w(__m256i a0,__m256i a1,const uint8_t*b){
 __m256i v=_mm256_add_epi32(l2w_half(a0,b),l2w_half(a1,b+32));
 __m128i s=_mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
 s=_mm_add_epi32(s,_mm_shuffle_epi32(s,0x4E)); s=_mm_add_epi32(s,_mm_shuffle_epi32(s,0xB1)); return _mm_cvtsi128_si32(s);}
__attribute__((target("avx2"))) static inline int d_l2w(const uint8_t*a,const uint8_t*b){
 return l2w(_mm256_loadu_si256((const __m256i*)a),_mm256_loadu_si256((const __m256i*)(a+32)),b);}
__attribute__((target("avx2"))) static inline void d4_l2w(const uint8_t*a,const uint8_t*b,int*v){
 __m256i a0=_mm256_loadu_si256((const __m256i*)a),a1=_mm256_loadu_si256((const __m256i*)(a+32));
 for(int l=0;l<4;l++)v[l]=l2w(a0,a1,b+(size_t)l*64);}
extern "C" void nn_l2w(const uint8_t*a,const uint8_t*b,int n,int m,int t,int*o){nn_rows(n,m,t,[&](int i,int j){return d_l2w(a+(size_t)i*64,b+(size_t)j*64);},[&](int i,int j,int*v){d4_l2w(a+(size_t)i*64,b+(size_t)j*64,v);},o);}
'''
SRC = sk.CPP + EXTRA
_dir = Path(tempfile.mkdtemp(prefix='rules_kernels_')); (_dir / 'k.cpp').write_text(SRC)
subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-fopenmp', str(_dir / 'k.cpp'), '-o', str(_dir / 'k.so')], check=True)
LIB = ctypes.CDLL(str(_dir / 'k.so')); VP, CI = ctypes.c_void_p, ctypes.c_int
for nm in ('nn_n4l1', 'nn_l2w'): getattr(LIB, nm).argtypes = [VP, VP, CI, CI, CI, VP]; getattr(LIB, nm).restype = None


def nn_new(fn, q, db):
    out = np.empty(len(q), np.int32); getattr(LIB, fn)(sk.ptr(q), sk.ptr(db), len(q), len(db), 2, sk.ptr(out)); return out


E = np.load(INPUTS / 'edges_all.npz')
RULES = ['uniform', 'percentile', 'quantile', 'lloyd', 'uniform_shared', 'quantile_shared']
hp = f.read_pair_cache(CACHE / 'hpatches_cache' / 'hpatches_pairs.npz')
seen, chunks = set(), []
for p in hp:
    scene = p['name'].split('/')[0]
    if scene not in seen: seen.add(scene); chunks.append(p['d1'])
    chunks.append(p['d2'])
DB_ALL = np.ascontiguousarray(np.concatenate(chunks), np.float32); del hp, chunks
coco = f.read_pair_cache(CACHE / 'coco' / 'test_pairs.npz')
QUERIES = [np.ascontiguousarray(coco[k]['d1'], np.float32) for k in (0, 3, 6)]


def float_nn(q, db, block=16384):
    best = np.full(len(q), -np.inf, np.float32); arg = np.zeros(len(q), np.int64)
    for s in range(0, len(db), block):
        S = q @ db[s:s + block].T; j = S.argmax(1); v = S[np.arange(len(q)), j]
        upd = v > best; best[upd] = v[upd]; arg[upd] = j[upd] + s
    return arg


# name -> (format, bits, rule, distance, bytes, qenc, denc, search, edges)
M = {'float32_blas': ('float', 0, '-', 'cosine', 256, lambda x: x, lambda x: x, float_nn, None)}
for r in RULES:
    if GROUP.startswith('thermo'):   # thermo = all three, thermo2 / thermo3 / thermo4 = one bit-width
        for bits, L in [(b, l) for b, l in ((2, 4), (3, 8), (4, 16)) if GROUP in ('thermo', f'thermo{b}')]:
            e = E[f'{r}_{L}']; P = L - 1
            M[f'thermo{bits}_{r}_L1'] = ('thermometer', bits, r, 'L1', P * 8,
                (lambda x, e=e, P=P: np.ascontiguousarray(sk.thermo_aos(sk.codes(x, e), P))),
                (lambda x, e=e, P=P: np.ascontiguousarray(sk.thermo_aos(sk.codes(x, e), P).T)),
                (lambda q, d, P=P: K.nn('thermo', q, d, planes=P)), e)
    if GROUP == 'packed4':
        e = E[f'{r}_16']; enc = (lambda x, e=e: sk.pack4(sk.codes(x, e)))
        M[f'packed4_{r}_L1'] = ('packed', 4, r, 'L1', 32, enc, enc, (lambda q, d: nn_new('nn_n4l1', q, d)), e)
        M[f'packed4_{r}_L2'] = ('packed', 4, r, 'L2', 32, enc, enc, (lambda q, d: K.nn('n4', q, d)), e)
    if GROUP == 'packed8':
        e = E[f'{r}_256']; enc = (lambda x, e=e: np.ascontiguousarray(sk.codes(x, e)))
        M[f'packed8_{r}_L1'] = ('packed', 8, r, 'L1', 64, enc, enc, (lambda q, d: K.nn('l1', q, d)), e)
        M[f'packed8_{r}_L2'] = ('packed', 8, r, 'L2', 64, enc, enc, (lambda q, d: nn_new('nn_l2w', q, d)), e)


def verify():
    rng = np.random.default_rng(1117); q = QUERIES[0][:70]
    for db in (DB_ALL[rng.choice(len(DB_ALL), 5003, replace=False)], DB_ALL[:3], DB_ALL[:4097]):
        for name, (_, _, _, dist, _, qe, de, search, e) in M.items():
            got = np.asarray(search(qe(q), de(db)))
            if e is None: ref = (q @ db.T).argmax(1)
            else:
                a, b = sk.codes(q, e).astype(np.int64), sk.codes(db, e).astype(np.int64)
                D = np.abs(a[:, None] - b[None]).sum(2) if dist == 'L1' else ((a[:, None] - b[None]) ** 2).sum(2)
                ref = sk.ref_nn(D)
            assert np.array_equal(got, ref), (name, len(db))
    print('exact verification passed', len(M), 'arms', flush=True)


verify()


def timed(fn, n_rep):
    fn(); v = []
    for _ in range(n_rep):
        s = time.perf_counter(); fn(); v.append(1000 * (time.perf_counter() - s))
    return float(np.median(v)), v


db = DB_ALL[:N]; reps = 5 if N <= 65536 else 3
enc = {name: m[6](db) for name, m in M.items()}
names = list(M); rows = []
for qi, q in enumerate(QUERIES):
    sh_ = (qi * 7) % len(names); order = names[sh_:] + names[:sh_]
    for name in order:
        fmt, bits, rule, dist, nbytes, qe_f, _, search, _ = M[name]
        qe = qe_f(q); de = enc[name]
        med, allv = timed(lambda: search(qe, de), reps)
        rows.append(dict(N=N, group=GROUP, query=qi, method=name, format=fmt, bits=bits, rule=rule, distance=dist,
                         bytes=nbytes, ms_median=med, ms_all=json.dumps([round(x, 3) for x in allv])))
df = pd.DataFrame(rows)
fl = df[df.method == 'float32_blas'].ms_median.median()
df['float_ms_same_call'] = fl
df.to_csv(OUT / f'per_query_{GROUP}_{N}.csv', index=False)
shx = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout
(OUT / f'environment_{GROUP}_{N}.json').write_text(json.dumps(dict(
    date='2026-11-17', platform=platform.platform(), numpy=np.__version__, threads=2, N=N, group=GROUP,
    lscpu=shx("lscpu | grep -E 'Model name|^CPU\\(s\\)|MHz'"), loadavg=shx('cat /proc/loadavg').strip(),
    kernel_source_sha256=hashlib.sha256(SRC.encode()).hexdigest(), scale_kernels_sha256=K.source_sha256,
    repeats=f'{reps}; 1 warmup; median per query set, then median over 3 query sets'), indent=2))
s = df.groupby('method').ms_median.median()
print((fl / s).round(2).to_string())

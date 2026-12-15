"""2026-11-17 speed of the storage formats chosen for the report: two-image mutual matching (speed only).

Same protocol as 2026-11-08_fair_speed (3 warm-up + 9 repetitions per pair, rotating method order, exact MNN with
smallest index on ties, 2 threads, extraction excluded; encode, pre-encoded matching and total timed separately).
The float baseline, the int8 arm, the encoders and the fused MNN loop are imported unchanged from that experiment;
the thermometer arms use the unchanged 2026-10-14 ThermometerVariant with 4, 8 and 16 levels.
New code: a packed 4-bit L2 distance inside the same fused MNN loop (distance copied from 2026-11-08_scaling).
All arms are timed in one session on one machine, so ratios to float do not mix machines.

usage: python run_two_image.py CACHE_DIR OUT_DIR START END      (HPatches pairs [START, END); several calls,
       one chunk each, fit the 180 s limit of the desktop VM shell; summarize_two_image.py merges them)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import sys, json, time, ctypes, hashlib, platform, subprocess, tempfile
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
FAIR = HERE.parent / '2026-11-08_fair_speed'; SCAL = HERE.parent / '2026-11-08_scaling'
CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2]); START, END = int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, str(FAIR / 'inputs' / 'orig_code')); sys.path.insert(0, str(FAIR))
import features as f
from optimized import ThermometerVariant
import speed_kernels as sk

THREADS, WARMUP, REPEATS, VERIFY_PAIRS = 2, 3, 9, 20
OUT.mkdir(parents=True, exist_ok=True)
E = np.load(SCAL / 'inputs' / 'edges_all.npz')
c32 = lambda e: np.ascontiguousarray(e, np.float32)
EDGES = {4: c32(E['quantile_4']), 8: c32(np.load(FAIR / 'inputs' / 'fixed_quantile_edges.npz')['bins_8']), 16: c32(E['quantile_16'])}
P16 = c32(E['percentile_16']); P16T = np.ascontiguousarray(P16.T)
ET = {L: np.ascontiguousarray(e.T) for L, e in EDGES.items()}
calibration = np.load(CACHE / 'coco' / 'calibration.npy')
INV = np.float32(127.0 / float(np.abs(calibration).max()))
K = sk.Kernels(THREADS)
TH = {L: ThermometerVariant(L, EDGES[L]) for L in (4, 8, 16)}

# ---- packed 4-bit L2 inside the fused MNN loop of speed_kernels (appended to its unchanged source) ----
EXTRA = r'''
__attribute__((target("avx2"))) static inline __m256i absd_p(__m256i x,__m256i y){return _mm256_sub_epi8(_mm256_max_epu8(x,y),_mm256_min_epu8(x,y));}
__attribute__((target("avx2"))) static inline __m256i n4_lanes(__m256i alo,__m256i ahi,const uint8_t*b){
 __m256i x=_mm256_loadu_si256((const __m256i*)b),mk=_mm256_set1_epi8(15);
 __m256i dl=absd_p(alo,_mm256_and_si256(x,mk)),dh=absd_p(ahi,_mm256_and_si256(_mm256_srli_epi16(x,4),mk));
 return _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(dl,dl),_mm256_maddubs_epi16(dh,dh)),_mm256_set1_epi16(1));}
__attribute__((target("avx2"))) static inline int d_n4(const uint8_t*a,const uint8_t*b){
 __m256i x=_mm256_loadu_si256((const __m256i*)a),mk=_mm256_set1_epi8(15);
 return hsum_epi32(n4_lanes(_mm256_and_si256(x,mk),_mm256_and_si256(_mm256_srli_epi16(x,4),mk),b));}
__attribute__((target("avx2"))) static inline void d4_n4(const uint8_t*a,const uint8_t*b,int*o){
 __m256i x=_mm256_loadu_si256((const __m256i*)a),mk=_mm256_set1_epi8(15);
 __m256i lo=_mm256_and_si256(x,mk),hi=_mm256_and_si256(_mm256_srli_epi16(x,4),mk);
 reduce4_epi32(n4_lanes(lo,hi,b),n4_lanes(lo,hi,b+32),n4_lanes(lo,hi,b+64),n4_lanes(lo,hi,b+96),o,1);}
extern "C" void pack4(const uint8_t*c,int n,uint8_t*out){
 for(int i=0;i<n;i++)for(int k=0;k<32;k++)out[(size_t)i*32+k]=(uint8_t)(c[(size_t)i*64+2*k]|(c[(size_t)i*64+2*k+1]<<4));}
extern "C" void mnn_n4(const uint8_t*a,const uint8_t*b,int n,int m,int t,int*ab,int*ba){fused_mnn<int>(n,m,t,[&](int i,int j){return d_n4(a+(size_t)i*32,b+(size_t)j*32);},[&](int i,int j,int*v){d4_n4(a+(size_t)i*32,b+(size_t)j*32,v);},ab,ba);}
'''
SRC = sk.CPP + EXTRA
_dir = Path(tempfile.mkdtemp(prefix='formats_kernels_')); (_dir / 'k.cpp').write_text(SRC)
subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-fopenmp', str(_dir / 'k.cpp'), '-o', str(_dir / 'k.so')], check=True)
LIB = ctypes.CDLL(str(_dir / 'k.so')); VP, CI = ctypes.c_void_p, ctypes.c_int
LIB.pack4.argtypes = [VP, CI, VP]; LIB.pack4.restype = None
LIB.mnn_n4.argtypes = [VP, VP, CI, CI, CI, VP, VP]; LIB.mnn_n4.restype = None


def enc_packed(x):
    c = K.encode_bins(x, P16T, 16); out = np.empty((len(c), 32), np.uint8)
    LIB.pack4(sk.ptr(c), len(c), sk.ptr(out)); return out


def mnn_packed(a, b):
    n, m = len(a), len(b); ab = np.empty(n, np.int32); ba = np.empty(m, np.int32)
    LIB.mnn_n4(sk.ptr(a), sk.ptr(b), n, m, THREADS, sk.ptr(ab), sk.ptr(ba))
    i = np.flatnonzero(ba[ab] == np.arange(n)); return i, ab[i].astype(np.int64)


def blas_single_gemm(a, b):   # verbatim from 2026-11-08_fair_speed/run_speed.py
    S = a @ b.T; r = S.argmax(1); c = S.argmax(0); i = np.flatnonzero(c[r] == np.arange(len(r))); return i, r[i]


def th(L): return (lambda a, b: (TH[L].encode(a), TH[L].soa(TH[L].encode(b)))), (lambda s: TH[L].match(*s))
# name -> (bytes per descriptor, encode(a,b)->state, match(state)->(i,j))
METHODS = {
    'float_blas_single_gemm': (256, lambda a, b: (a, b), lambda s: blas_single_gemm(*s)),
    'int8_dot': (64, lambda a, b: (K.encode_int8(a, INV), K.encode_int8(b, INV)), lambda s: K.mnn('dot8', *s)),
    'thermo2bit_L1': (24, *th(4)), 'thermo3bit_L1': (56, *th(8)), 'thermo4bit_L1': (120, *th(16)),
    'packed4bit_L2': (32, lambda a, b: (enc_packed(a), enc_packed(b)), lambda s: mnn_packed(*s)),
}


def median_ms(fn):
    for _ in range(WARMUP): fn()
    v = []
    for _ in range(REPEATS):
        s = time.perf_counter(); fn(); v.append(1000 * (time.perf_counter() - s))
    return float(np.median(v)), max(v) / min(v)


def mnn_ref(D):   # NumPy reference, smallest index on ties
    ab = D.argmin(1); ba = D.argmin(0); i = np.flatnonzero(ba[ab] == np.arange(len(D))); return i, ab[i]


def check_exact(a, b, res):
    for L, name in ((4, 'thermo2bit_L1'), (8, 'thermo3bit_L1'), (16, 'thermo4bit_L1')):
        ca, cb = K.encode_bins(a, ET[L], L), K.encode_bins(b, ET[L], L)
        assert np.array_equal(ca, sk.ref_codes(a, EDGES[L]))
        D = np.abs(ca.astype(np.int64)[:, None] - cb.astype(np.int64)[None]).sum(2)
        for x, y in zip(res[name], mnn_ref(D)): assert np.array_equal(x, y), name
    ca, cb = sk.ref_codes(a, P16).astype(np.int64), sk.ref_codes(b, P16).astype(np.int64)
    for x, y in zip(res['packed4bit_L2'], mnn_ref(((ca[:, None] - cb[None]) ** 2).sum(2))): assert np.array_equal(x, y), 'packed'


pairs = f.read_pair_cache(CACHE / 'hpatches_cache' / 'hpatches_pairs.npz')[START:END]
names = list(METHODS); rows = []
for k, p in enumerate(pairs):
    ix = START + k
    a = np.ascontiguousarray(p['d1'], np.float32); b = np.ascontiguousarray(p['d2'], np.float32)
    shift = ix % len(names); order = names[shift:] + names[:shift]
    res = {}
    for name in order:
        nbytes, enc, match = METHODS[name]
        state = enc(a, b); i, j = match(state); res[name] = (np.asarray(i), np.asarray(j))
        enc_ms, _ = median_ms(lambda: enc(a, b)); match_ms, _ = median_ms(lambda: match(state))
        total_ms, spread = median_ms(lambda: match(enc(a, b)))
        err = np.linalg.norm(f.project(p['k1'][res[name][0]], p['H']) - p['k2'][res[name][1]], axis=1)
        rows.append(dict(pair_index=ix, pair=p['name'], method=name, n=len(a), m=len(b), mutual=len(i),
                         correct_3px=int((err < 3).sum()), encode_ms=enc_ms, preencoded_matching_ms=match_ms,
                         total_ms=total_ms, total_repeat_max_over_min=spread, descriptor_bytes=nbytes))
    if k < VERIFY_PAIRS: check_exact(a, b, res)
    # thermometer and packed codes of the same edges must give the matches of the byte kernels on every pair
    for L, name in ((4, 'thermo2bit_L1'), (8, 'thermo3bit_L1'), (16, 'thermo4bit_L1')):
        ref = K.mnn('l1', K.encode_bins(a, ET[L], L), K.encode_bins(b, ET[L], L))
        for x, y in zip(res[name], ref): assert np.array_equal(x, y), (name, ix)
    ref = K.mnn('l2', K.encode_bins(a, P16T, 16), K.encode_bins(b, P16T, 16))
    for x, y in zip(res['packed4bit_L2'], ref): assert np.array_equal(x, y), ('packed', ix)

df = pd.DataFrame(rows); df.to_csv(OUT / f'per_pair_{START:04d}_{END:04d}.csv', index=False)
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout
(OUT / f'environment_{START:04d}_{END:04d}.json').write_text(json.dumps(dict(
    date='2026-11-17', platform=platform.platform(), numpy=np.__version__, threads=THREADS, warmup=WARMUP, repeats=REPEATS,
    lscpu=sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|MHz'"), loadavg=sh('cat /proc/loadavg').strip(),
    kernel_source_sha256=hashlib.sha256(SRC.encode()).hexdigest(), speed_kernels_sha256=K.source_sha256,
    exact_verification=f'first {VERIFY_PAIRS} pairs of the chunk vs NumPy; every pair vs byte kernels',
    edges=dict(thermo2bit='quantile_4', thermo3bit='2026-10-14 quantile 8 levels', thermo4bit='quantile_16', packed4bit='percentile_16')), indent=2))
print(df.groupby('method')[['encode_ms', 'preencoded_matching_ms', 'total_ms']].median().round(3).to_string())
print('pairs', START, END, 'verified ok')

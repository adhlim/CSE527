"""FAISS baseline vs 8-bin thermometer codes: query->DB 1-NN, recall@1 / time / memory. Diagnostic, 2026-12-03.
usage: python run_faiss.py DATA_DIR OUT.csv N THREADS FAMILIES   (FAMILIES: comma list of flat,ivf,hnsw,pq)
DATA_DIR holds query_unique.f32, pool_unique.f32 and et.f32 (7x64 edges, transposed)."""
import sys, time, os, csv, numpy as np, faiss
from pathlib import Path
D, OUT, N, T, FAM = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(',')
NLIST = int(os.environ.get('NLIST', '4096')); REPS = 3
q = np.fromfile(D / 'query_unique.f32', np.float32).reshape(-1, 64)
db = np.ascontiguousarray(np.fromfile(D / 'pool_unique.f32', np.float32).reshape(-1, 64)[:N])
et = np.ascontiguousarray(np.fromfile(D / 'et.f32', np.float32).reshape(7, 64))
print('db', db.shape, 'norm range', float(np.linalg.norm(db, axis=1).min()), float(np.linalg.norm(db, axis=1).max()), flush=True)

def thermo_bits(x):   # 8 bins -> 7 thermometer bits per dim; Hamming == L1 on bin indices
    out = np.empty((len(x), 56), np.uint8)
    for s in range(0, len(x), 100000):
        b = (x[s:s+100000, :, None] > et.T[None]).reshape(-1, 448)
        out[s:s+100000] = np.packbits(b, axis=1)
    return out
qb, dbb = thermo_bits(q), thermo_bits(db)
faiss.omp_set_num_threads(T)
# geometric correctness: the query is the d1 of COCO pair 0; DB images 0,1,2 are its three warped views (k2, H from the cache)
P = np.load(D / 'partners.npz'); K1, K2, HH = P['k1'], P['k2'], P['H']
def proj(H, p):
    v = np.c_[p, np.ones(len(p))] @ H.T; return v[:, :2] / v[:, 2:3]
def geo_rate(res, Hs):
    ok = np.zeros(len(res), bool)
    for i, r in enumerate(res):
        w = int(r) // 1000
        if w < 3: ok[i] = np.linalg.norm(K2[w][int(r) % 1000] - proj(Hs[w], K1[i:i+1])[0]) < 3.0
    return float(ok.mean())

def med_ms(fn):
    fn(); v = []
    for _ in range(REPS):
        s = time.perf_counter(); fn(); v.append(1000 * (time.perf_counter() - s))
    return float(np.median(v))
def index_mb(ix, binary=False):
    return len(faiss.serialize_index_binary(ix) if binary else faiss.serialize_index(ix)) / 1e6

# exact ground truths
fl = faiss.IndexFlatIP(64); fl.add(db); _, gt_f = fl.search(q, 1); gt_f = gt_f[:, 0]
bf = faiss.IndexBinaryFlat(448); bf.add(dbb); dist_b, gt_b = bf.search(qb, 1); gt_b = gt_b[:, 0]
new = not OUT.exists()
fo = open(OUT, 'a', newline=''); w = csv.writer(fo)
if new: w.writerow(['N', 'threads', 'family', 'index', 'params', 'build_s', 'search_ms_1000q', 'recall_vs_float_exact', 'recall_vs_own_exact', 'index_MB', 'bytes_per_vec', 'correct_nn_rate'])
rate_H, rate_Hinv = geo_rate(gt_f, HH), geo_rate(gt_f, np.linalg.inv(HH))
HS = HH if rate_H >= rate_Hinv else np.linalg.inv(HH)
print(f'direction check on float exact NN: H -> {rate_H:.3f}, inv(H) -> {rate_Hinv:.3f}; using {"H" if rate_H >= rate_Hinv else "inv(H)"}', flush=True)
def log(fam, name, params, build_s, ms, res, own, mb, bpv):
    rf = float((res == gt_f).mean()); ro = float((res == own).mean()); cr = geo_rate(res, HS)
    w.writerow([N, T, fam, name, params, round(build_s, 2), round(ms, 2), round(rf, 4), round(ro, 4), round(mb, 1), bpv, round(cr, 4)]); fo.flush()
    print(f'{fam:5s} {name:14s} {params:22s} build {build_s:6.1f}s search {ms:9.2f}ms recall_f {rf:.3f} recall_own {ro:.3f} correct_nn {cr:.3f} {mb:7.1f}MB', flush=True)

if 'flat' in FAM:
    log('flat', 'FlatIP', '', 0, med_ms(lambda: fl.search(q, 1)), fl.search(q, 1)[1][:, 0], gt_f, index_mb(fl), 256)
    log('flat', 'BinaryFlat', 'bits=448', 0, med_ms(lambda: bf.search(qb, 1)), gt_b, gt_b, index_mb(bf, True), 56)
    try:
        import speed_kernels as sk
        K = sk.Kernels(T); cb, cdb = K.encode_bins(q, et, 8), K.encode_bins(db, et, 8)
        log('flat', 'myAVX2_float', 'fused MNN', 0, med_ms(lambda: K.mnn('float', q, db)), gt_f, gt_f, db.nbytes / 1e6, 256)
        log('flat', 'myAVX2_byteL1', 'fused MNN', 0, med_ms(lambda: K.mnn('l1', cb, cdb)), gt_b, gt_b, cdb.nbytes / 1e6, 64)
    except Exception as e: print('my kernels skipped:', e)
if 'ivf' in FAM:
    rng = np.random.default_rng(0); tr = rng.choice(N, min(N, 100000), replace=False)
    t0 = time.perf_counter(); qf = faiss.IndexFlatIP(64); iv = faiss.IndexIVFFlat(qf, 64, NLIST, faiss.METRIC_INNER_PRODUCT)
    iv.train(db[tr]); iv.add(db); bs = time.perf_counter() - t0
    for npb in (1, 4, 16, 64):
        iv.nprobe = npb; log('ivf', 'IVFFlat', f'nlist={NLIST},nprobe={npb}', bs, med_ms(lambda: iv.search(q, 1)), iv.search(q, 1)[1][:, 0], gt_f, index_mb(iv), 256)
    t0 = time.perf_counter(); qq = faiss.IndexBinaryFlat(448); ib = faiss.IndexBinaryIVF(qq, 448, NLIST)
    ib.train(dbb[tr]); ib.add(dbb); bs = time.perf_counter() - t0
    for npb in (1, 4, 16, 64):
        ib.nprobe = npb; log('ivf', 'BinaryIVF', f'nlist={NLIST},nprobe={npb}', bs, med_ms(lambda: ib.search(qb, 1)), ib.search(qb, 1)[1][:, 0], gt_b, index_mb(ib, True), 56)
if 'pq' in FAM:
    rng = np.random.default_rng(0); tr = rng.choice(N, min(N, 100000), replace=False)
    for m in (16, 32):
        t0 = time.perf_counter(); qf = faiss.IndexFlatIP(64); ip = faiss.IndexIVFPQ(qf, 64, NLIST, m, 8, faiss.METRIC_INNER_PRODUCT)
        ip.train(db[tr]); ip.add(db); bs = time.perf_counter() - t0
        for npb in (4, 16, 64):
            ip.nprobe = npb; log('pq', f'IVFPQ{m}x8', f'nlist={NLIST},nprobe={npb}', bs, med_ms(lambda: ip.search(q, 1)), ip.search(q, 1)[1][:, 0], gt_f, index_mb(ip), m)
if 'hnsw' in FAM:
    t0 = time.perf_counter(); hf = faiss.IndexHNSWFlat(64, 32, faiss.METRIC_INNER_PRODUCT); hf.hnsw.efConstruction = 80; hf.add(db); bs = time.perf_counter() - t0
    for ef in (16, 64, 256):
        hf.hnsw.efSearch = ef; log('hnsw', 'HNSWFlat', f'M=32,efC=80,efS={ef}', bs, med_ms(lambda: hf.search(q, 1)), hf.search(q, 1)[1][:, 0], gt_f, index_mb(hf), 256)
    t0 = time.perf_counter(); hb = faiss.IndexBinaryHNSW(448, 32); hb.hnsw.efConstruction = 80; hb.add(dbb); bs = time.perf_counter() - t0
    for ef in (16, 64, 256):
        hb.hnsw.efSearch = ef; log('hnsw', 'BinaryHNSW', f'M=32,efC=80,efS={ef}', bs, med_ms(lambda: hb.search(qb, 1)), hb.search(qb, 1)[1][:, 0], gt_b, index_mb(hb, True), 56)
fo.close()

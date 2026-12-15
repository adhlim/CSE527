import sys, numpy as np
sys.path.insert(0, '../../2026-11-08_fair_speed')
import speed_kernels as sk
nat = '../native/data/'
q = np.fromfile('query_unique.f32', np.float32).reshape(-1,64)
pool = np.fromfile('pool_unique.f32', np.float32).reshape(-1,64)[:200000]
et = np.fromfile(nat+'et.f32', np.float32).reshape(7,64)
K = sk.Kernels(4)
qb = K.encode_bins(q, et, 8); db = K.encode_bins(pool, et, 8)
ab, _ = None, None
# query -> DB nearest neighbour by brute force (numpy, chunked) on L1 of bin indices == Hamming of 7-bit thermometer
top = np.full((len(qb), 2), 1 << 30, np.int32)
for s0 in range(0, len(db), 2000):
    D = np.abs(qb[:, None, :].astype(np.int16) - db[None, s0:s0 + 2000, :].astype(np.int16)).sum(2).astype(np.int32)
    c = np.partition(D, 1, axis=1)[:, :2]
    m = np.sort(np.concatenate([top, c], axis=1), axis=1)[:, :2]; top = m
best, second = top[:, 0], top[:, 1]
rng = np.random.default_rng(0)
rp = np.abs(qb[rng.integers(0,len(qb),100000)].astype(np.int16) - db[rng.integers(0,len(db),100000)].astype(np.int16)).sum(1)
pc = lambda a: np.percentile(a,[5,25,50,75,95]).round(1)
print('DB size', len(db), 'max possible dist 448')
print('NN dist percentiles 5/25/50/75/95:', pc(best))
print('2nd NN dist percentiles          :', pc(second))
print('random-pair dist percentiles     :', pc(rp))

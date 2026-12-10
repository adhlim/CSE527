"""Check dmatch against a numpy reference: the matches must be identical (indices and distances).
usage: python check.py DMATCH_EXE [DATA_DIR]
 - synthetic cases (several D, 1..7 edges, many ties) always run;
 - if DATA_DIR holds XFeat descriptor pairs (NAME_a.f32 / NAME_b.f32) and the 8-level edges file next to this script, those run too.
Reference: codes = (x > edge).sum, distance = L1 on codes (== Hamming of the thermometer code), mutual nearest neighbour,
ties to the smallest index (numpy argmin). For the 64-D pairs it is also compared with the project's float matcher
(thermometer vectors, squared Euclidean distance, argmin)."""
import sys, glob, os, subprocess, tempfile, numpy as np
exe = sys.argv[1]; data = sys.argv[2] if len(sys.argv) > 2 else None
here = os.path.dirname(os.path.abspath(__file__)); tmp = tempfile.mkdtemp()
def ref(A, B, E):                                   # E: (D, L)
    ca = (A[:, :, None] > E[None]).sum(-1).astype(np.int16); cb = (B[:, :, None] > E[None]).sum(-1).astype(np.int16)
    L1 = np.abs(ca[:, None, :] - cb[None]).sum(-1); r = L1.argmin(1); c = L1.argmin(0); i = np.flatnonzero(c[r] == np.arange(len(r)))
    return np.stack([i, r[i], L1[i, r[i]]], 1).reshape(-1, 3), ca, cb
def run(E, A, B, mode, extra=()):
    D = A.shape[1]; pe, pa, pb = (os.path.join(tmp, n) for n in ('e.f32', 'a.f32', 'b.f32'))
    E.T.copy().astype(np.float32).tofile(pe); A.astype(np.float32).tofile(pa); B.astype(np.float32).tofile(pb)
    o = subprocess.run([exe, '--edges', pe, '--dim', str(D), '--a', pa, '--b', pb, '--mode', mode, *extra], capture_output=True, text=True, check=True).stdout
    return np.array([[int(x) for x in l.split(',')] for l in o.splitlines()]).reshape(-1, 3)
def thermo_float_match(ca, cb):
    th = lambda c: (c[:, :, None] > np.arange(7)).reshape(len(c), -1).astype(np.float32)
    ta, tb = th(ca), th(cb); Dm = (ta ** 2).sum(1)[:, None] + (tb ** 2).sum(1)[None] - 2 * ta @ tb.T
    r = Dm.argmin(1); c = Dm.argmin(0); i = np.flatnonzero(c[r] == np.arange(len(r))); return np.stack([i, r[i]], 1)
bad = 0; rng = np.random.default_rng(0)
for D, L, na, nb in [(50, 3, 300, 200), (64, 7, 500, 500), (100, 5, 150, 400), (256, 7, 200, 200), (40, 1, 300, 300), (64, 7, 1, 1)]:
    E = np.sort(rng.normal(size=(D, L)).astype(np.float32), 1); A = rng.normal(size=(na, D)).astype(np.float32); B = rng.normal(size=(nb, D)).astype(np.float32)
    R, _, _ = ref(A, B, E); res = [np.array_equal(run(E, A, B, m, x), R) for m in ('byte', 'thermo') for x in ((), ('--threads', '1'))]
    print(f'synthetic D={D} edges={L} {na}x{nb}: {len(R)} matches, identical: {res}'); bad += res.count(False)
edges = os.path.join(here, 'xfeat_coco_8level_edges.f32')
if data and os.path.exists(edges):
    E = np.fromfile(edges, np.float32).reshape(7, 64).T
    for fa in sorted(glob.glob(os.path.join(data, '*_a.f32'))):
        fb = fa[:-6] + '_b.f32'
        if not os.path.exists(fb): continue
        A = np.fromfile(fa, np.float32).reshape(-1, 64); B = np.fromfile(fb, np.float32).reshape(-1, 64)
        R, ca, cb = ref(A, B, E); res = [np.array_equal(run(E, A, B, m, x), R) for m in ('byte', 'thermo') for x in ((), ('--threads', '1'))]
        same = np.array_equal(R[:, :2], thermo_float_match(ca, cb))
        print(f'{os.path.basename(fa)[:-6]}: {len(A)}x{len(B)} descriptors, {len(R)} matches, identical to numpy: {res}, identical to the float thermometer matcher: {same}')
        bad += res.count(False) + (not same)
print('ALL IDENTICAL' if bad == 0 else f'{bad} MISMATCHES'); sys.exit(1 if bad else 0)

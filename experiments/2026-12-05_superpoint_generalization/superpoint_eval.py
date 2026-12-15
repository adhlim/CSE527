"""2026-12-05 SuperPoint generalization of the post-hoc quantization (calibration + thermometer) on the XFeat/SIFT protocol.

Inputs (made on the PC by pack_hp.py + a small script, see SUPERPOINT_NOTES.md): INPUT_DIR with coco_images.zip, hp_i_.zip,
hp_v_.zip (HPatches already resized with features.resize_decode, lossless PNG) and pairs_meta.npz (names, stored homographies,
calibration/test file lists). WEIGHTS = superpoint_v1.pth (magicleap weights, as released with cvg/LightGlue).

SuperPoint: minimal re-implementation, strict weight loading; NMS radius 4, threshold 0.005, border 4, top-1000 by score,
descriptors bilinearly sampled (align_corners=True) from the 1/8 map and L2-normalised.
Calibration = 192 COCO calibration images (unwarped); test = 192 COCO warp pairs (geometry = stored XFeat H, photometric
gain U(.82,1.12) / bias U(-12,18) redrawn with seed 20261114) + 580 HPatches pairs. Exact mutual NN, correct = within 3 px.
usage: python superpoint_eval.py INPUT_DIR WEIGHTS OUT_DIR
"""
import sys, os, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as Fn
INP, WTS, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(os.cpu_count())


class SP(nn.Module):
    def __init__(s):
        super().__init__(); s.relu = nn.ReLU(True); s.pool = nn.MaxPool2d(2, 2)
        s.conv1a = nn.Conv2d(1, 64, 3, 1, 1); s.conv1b = nn.Conv2d(64, 64, 3, 1, 1); s.conv2a = nn.Conv2d(64, 64, 3, 1, 1); s.conv2b = nn.Conv2d(64, 64, 3, 1, 1)
        s.conv3a = nn.Conv2d(64, 128, 3, 1, 1); s.conv3b = nn.Conv2d(128, 128, 3, 1, 1); s.conv4a = nn.Conv2d(128, 128, 3, 1, 1); s.conv4b = nn.Conv2d(128, 128, 3, 1, 1)
        s.convPa = nn.Conv2d(128, 256, 3, 1, 1); s.convPb = nn.Conv2d(256, 65, 1); s.convDa = nn.Conv2d(128, 256, 3, 1, 1); s.convDb = nn.Conv2d(256, 256, 1)

    def forward(s, x):
        r = s.relu; x = r(s.conv1a(x)); x = r(s.conv1b(x)); x = s.pool(x); x = r(s.conv2a(x)); x = r(s.conv2b(x)); x = s.pool(x)
        x = r(s.conv3a(x)); x = r(s.conv3b(x)); x = s.pool(x); x = r(s.conv4a(x)); x = r(s.conv4b(x))
        return s.convPb(r(s.convPa(x))), s.convDb(r(s.convDa(x)))


net = SP(); net.load_state_dict(torch.load(WTS, map_location='cpu'), strict=True); net.eval()


@torch.no_grad()
def extract(img_bgr, k=1000, thr=0.005, nms=4, border=4):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.; sc, d = net(torch.from_numpy(g)[None, None]); h, w = g.shape
    p = Fn.softmax(sc, 1)[:, :-1]; b, _, hc, wc = p.shape
    p = p.permute(0, 2, 3, 1).reshape(b, hc, wc, 8, 8).permute(0, 1, 3, 2, 4).reshape(b, hc * 8, wc * 8)
    keep = (p == Fn.max_pool2d(p[None], nms * 2 + 1, 1, nms)[0]) & (p > thr); ys, xs = torch.nonzero(keep[0], as_tuple=True); s = p[0, ys, xs]
    m = (xs >= border) & (xs < w - border) & (ys >= border) & (ys < h - border); xs, ys, s = xs[m], ys[m], s[m]
    o = torch.argsort(s, descending=True)[:k]; kp = torch.stack([xs[o], ys[o]], 1).float(); dh, dw = d.shape[2:]
    kn = (kp - 4 + .5) / torch.tensor([dw * 8 - 4 - .5, dh * 8 - 4 - .5]) * 2 - 1
    ds = Fn.normalize(Fn.grid_sample(d, kn[None, None], mode='bilinear', align_corners=True)[0, :, 0].T, dim=1)
    return kp.numpy().astype(np.float32), ds.numpy().astype(np.float32)


def rd(raw, ms=640):   # == features.resize_decode
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR); h, w = im.shape[:2]; s = min(1, ms / max(h, w))
    return cv2.resize(im, (max(64, int(w * s) // 32 * 32), max(64, int(h * s) // 32 * 32)))


meta = np.load(INP / 'pairs_meta.npz', allow_pickle=True)
calib, coco_names, coco_H, hp_names, hp_H = list(meta['calib_files']), list(meta['coco_names']), meta['coco_H'], list(meta['hp_names']), meta['hp_H']
t0 = time.time(); pairs = {'COCO_synthetic': [], 'HPatches': []}
with zipfile.ZipFile(INP / 'coco_images.zip') as z:
    cal = np.concatenate([extract(rd(z.read(n)))[1] for n in calib]); rng = np.random.default_rng(20261114); cur = None
    for nm, H in zip(coco_names, coco_H):
        base = nm.split('/')[0]
        if cur is None or cur[0] != base: img = rd(z.read(base)); cur = (base, img, extract(img))
        img = cur[1]; h, w = img.shape[:2]; k1, d1 = cur[2]
        im = cv2.warpPerspective(img, H, (w, h), borderMode=cv2.BORDER_CONSTANT)
        im = np.clip(im.astype(np.float32) * rng.uniform(.82, 1.12) + rng.uniform(-12, 18), 0, 255).astype(np.uint8)
        k2, d2 = extract(im); pairs['COCO_synthetic'].append((nm, d1, d2, k1, k2, H))
zmap = {}
for zz in [zipfile.ZipFile(INP / 'hp_i_.zip'), zipfile.ZipFile(INP / 'hp_v_.zip')]:
    for n in zz.namelist(): zmap[n] = zz
cache = {}
def load(scene, i):
    if (scene, i) not in cache: n = f'{scene}/{i}.png'; cache[(scene, i)] = extract(cv2.imdecode(np.frombuffer(zmap[n].read(n), np.uint8), cv2.IMREAD_COLOR))
    return cache[(scene, i)]
for nm, H in zip(hp_names, hp_H):
    scene, ij = nm.split('/'); i, j = ij.split('-')
    if cache and next(iter(cache))[0] != scene: cache.clear()
    k1, d1 = load(scene, i); k2, d2 = load(scene, j); pairs['HPatches'].append((nm, d1, d2, k1, k2, H))
print('extraction', round(time.time() - t0), 's; calibration descriptors', len(cal), flush=True)

cal = cal / np.linalg.norm(cal, axis=1, keepdims=True); D = cal.shape[1]; STR = ['uniform', 'quantile', 'lloyd']; LV = [4, 8, 16]


def lloyd_1d(v, L, iters=60):
    v = np.sort(v); cs = np.concatenate([[0.], np.cumsum(v, dtype=np.float64)]); e = np.quantile(v, np.arange(1, L) / L)
    for _ in range(iters):
        idx = np.concatenate([[0], np.searchsorted(v, e, side='right'), [len(v)]]); cnt = np.diff(idx); s = cs[idx[1:]] - cs[idx[:-1]]
        c = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        if np.isnan(c).any(): c = pd.Series(c).interpolate(limit_direction='both').to_numpy()
        new = (c[:-1] + c[1:]) / 2
        if np.allclose(new, e, rtol=0, atol=1e-9): break
        e = new
    return e


def fit_edges(z, st, L):
    t = np.arange(1, L) / L
    if st == 'uniform': lo, hi = z.min(0), z.max(0); return (lo[:, None] + (hi - lo)[:, None] * t[None]).astype(np.float32)
    if st == 'quantile': return np.quantile(z, t, axis=0).T.astype(np.float32)
    return np.stack([lloyd_1d(z[:, d].astype(np.float64), L) for d in range(z.shape[1])]).astype(np.float32)


def codes(z, e): return (z[:, :, None] > e[None]).sum(-1).astype(np.int16)
def table(z, e, L):
    c = codes(z, e); t = np.zeros((z.shape[1], L), np.float32)
    for d in range(z.shape[1]):
        n = np.bincount(c[:, d], minlength=L); s = np.bincount(c[:, d], weights=z[:, d], minlength=L)
        mids = np.concatenate([[e[d][0]], (e[d][:-1] + e[d][1:]) / 2, [e[d][-1]]]); t[d] = np.where(n > 0, s / np.maximum(n, 1), mids)
    return t


E = {(st, L): fit_edges(cal, st, L) for st in STR for L in LV}; T = {k: table(cal, E[k], k[1]) for k in E}
def unit(x): return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
def mnn(Dm): r = Dm.argmin(1); c = Dm.argmin(0); i = np.flatnonzero(c[r] == np.arange(len(r))); return i, r[i]
def l2(a, b): return (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
def proj(k, H): p = np.c_[k, np.ones(len(k))] @ H.T; return p[:, :2] / p[:, 2:3]
ar = np.arange(D)[None]; rows = []
for label, P in pairs.items():
    for nm, d1, d2, k1, k2, H in P:
        sc = nm.split('/')[0]; cat = 'illumination' if sc.startswith('i_') else 'viewpoint' if sc.startswith('v_') else 'synthetic'
        def rec(fam, st, L, dist, nb, ij):
            i, j = ij; err = np.linalg.norm(proj(k1[i], H) - k2[j], axis=1)
            rows.append(dict(dataset=label, category=cat, pair=nm, family=fam, strategy=st, levels=L, distance=dist, bytes=nb, mutual=len(i), correct_3px=int((err < 3).sum()), correct_1px=int((err < 1).sum())))
        rec('float', 'none', 0, 'cosine', 4 * D, mnn(-(d1 @ d2.T)))
        for st in STR:
            for L in LV:
                e, t = E[st, L], T[st, L]; ca, cb = codes(d1, e), codes(d2, e); nb = D * int(np.log2(L)) // 8   # index bytes; thermometer = D*(L-1)/8
                rec('scalar', st, L, 'idx_L2', nb, mnn(l2(ca.astype(np.float32), cb.astype(np.float32))))
                rec('scalar', st, L, 'recon_cos', nb, mnn(-(unit(t[ar, ca]) @ unit(t[ar, cb]).T)))
                if L <= 8:
                    ta = (ca[:, :, None] > np.arange(L - 1)).reshape(len(d1), -1).astype(np.float32); tb = (cb[:, :, None] > np.arange(L - 1)).reshape(len(d2), -1).astype(np.float32)
                    rec('scalar', st, L, 'idx_L1', nb, mnn(ta @ (1 - tb).T + (1 - ta) @ tb.T))
    print(label, 'done', round(time.time() - t0), 's', flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT / 'per_pair_superpoint.csv.gz', index=False)
S = []
for lab, d in [('COCO_synthetic', df[df.dataset == 'COCO_synthetic']), ('HPatches_all', df[df.dataset == 'HPatches']),
               ('HPatches_illumination', df[df.category == 'illumination']), ('HPatches_viewpoint', df[df.category == 'viewpoint'])]:
    g = d.groupby(['family', 'strategy', 'levels', 'distance', 'bytes']).agg(mutual=('mutual', 'sum'), c3=('correct_3px', 'sum'), n=('pair', 'count')).reset_index()
    g['prec3'] = 100 * g.c3 / g.mutual; g['subset'] = lab; g['correct_vs_float_pct'] = 100 * g.c3 / g[g.family == 'float'].c3.iloc[0]; S.append(g)
pd.concat(S).to_csv(OUT / 'superpoint_summary.csv', index=False); print('summary written')

"""2026-12-05 real-photo case study: XFeat float vs 8-bin thermometer matching + geometric verification.

For every scene folder under PHOTO_ROOT (images sorted by name) all image pairs are matched twice with exact mutual NN:
  float : cosine on L2-normalised 64-d XFeat descriptors (top_k=1000, frozen pinned XFeat commit)
  binary: 8-bin thermometer code with the fixed COCO quantile edges (bins_8), Hamming == L1 on bin indices
Both match sets are verified with MAGSAC fundamental matrix (1 px) and a MAGSAC homography (3 px) -- no ground truth
exists for real photos, so inlier counts / inlier ratio and the float/binary agreement are the reported quantities.
Images use the same resize as every other experiment (max side 640, sides // 32). cv2.imread applies EXIF orientation.
Timings printed here are numpy matching times on this machine, informational only (speed claims come from the C++ runs).

usage: python real_photos.py XFEAT_REPO EDGES.npz PHOTO_ROOT OUT_DIR [max_scenes]
"""
import sys, time, itertools
from pathlib import Path
import numpy as np, cv2, torch
XR, EDGES, ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True); (OUT / 'figures').mkdir(exist_ok=True)
sys.path.insert(0, str(XR.resolve())); from modules.xfeat import XFeat
torch.set_num_threads(2); torch.manual_seed(20261011)
model = XFeat(top_k=1000)
for p in model.parameters(): p.requires_grad_(False)
E = np.load(EDGES)['bins_8'].astype(np.float32); L = 8   # (64, 7)
EXT = {'.jpg', '.jpeg', '.png', '.heic', '.bmp'}


def load(path, max_side=640):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None: raise ValueError(f'unreadable {path}')
    h, w = im.shape[:2]; s = min(1, max_side / max(h, w))
    return cv2.resize(im, (max(64, int(w * s) // 32 * 32), max(64, int(h * s) // 32 * 32)), interpolation=cv2.INTER_AREA)


def extract(img):
    t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1)[None].float() / 255.
    t0 = time.perf_counter()
    with torch.inference_mode(): f = model.detectAndCompute(t, top_k=1000)[0]
    dt = time.perf_counter() - t0
    d = f['descriptors'].cpu().numpy().astype(np.float32); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    return f['keypoints'].cpu().numpy().astype(np.float32), np.ascontiguousarray(d), dt


def codes(d): return (d[:, :, None] > E[None]).sum(-1).astype(np.int8)       # (n, 64) values 0..7
def thermo(c): return (c[:, :, None] > np.arange(L - 1)).reshape(len(c), -1).astype(np.float32)


def mnn(Dm):
    r = Dm.argmin(1); c = Dm.argmin(0); i = np.flatnonzero(c[r] == np.arange(len(r))); return i, r[i]


def verify(p1, p2):
    out = dict(F=0, H=0)
    if len(p1) >= 8:
        F, m = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, 1.0, 0.999, 10000)
        if F is not None and m is not None: out['F'] = int(m.sum()); out['Fmask'] = m.ravel().astype(bool)
    if len(p1) >= 4:
        H, m = cv2.findHomography(p1, p2, cv2.USAC_MAGSAC, 3.0)
        if H is not None and m is not None: out['H'] = int(m.sum())
    return out


def draw(im1, im2, p1, p2, mask, title):
    h = max(im1.shape[0], im2.shape[0]); canvas = np.zeros((h, im1.shape[1] + im2.shape[1], 3), np.uint8)
    canvas[:im1.shape[0], :im1.shape[1]] = im1; canvas[:im2.shape[0], im1.shape[1]:] = im2; off = im1.shape[1]
    sel = np.flatnonzero(mask); sel = np.random.default_rng(0).choice(sel, min(len(sel), 100), replace=False) if len(sel) else sel   # draw at most 100 inlier lines
    for (x1, y1), (x2, y2) in zip(p1[sel], p2[sel]):
        if True: cv2.line(canvas, (int(x1), int(y1)), (int(x2) + off, int(y2)), (60, 220, 60), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (0, 0, 0), -1); cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


rows = []; scenes = sorted(d for d in ROOT.iterdir() if d.is_dir())[:(int(sys.argv[5]) if len(sys.argv) > 5 else None)]
for sd in scenes:
    files = sorted(f for f in sd.iterdir() if f.suffix.lower() in EXT)
    if len(files) < 2: continue
    imgs = [load(f) for f in files]; feats = [extract(i) for i in imgs]; cs = [codes(f[1]) for f in feats]; ts = [thermo(c) for c in cs]
    ext_ms = 1e3 * np.mean([f[2] for f in feats]); scene_rows = []
    for a, b in itertools.combinations(range(len(files)), 2):
        (k1, d1, _), (k2, d2, _) = feats[a], feats[b]
        t0 = time.perf_counter(); fi, fj = mnn(-(d1 @ d2.T)); tf = time.perf_counter() - t0
        t0 = time.perf_counter(); bi, bj = mnn(ts[a] @ (1 - ts[b]).T + (1 - ts[a]) @ ts[b].T); tb = time.perf_counter() - t0
        vf, vb = verify(k1[fi], k2[fj]), verify(k1[bi], k2[bj])
        sf, sb = set(zip(fi.tolist(), fj.tolist())), set(zip(bi.tolist(), bj.tolist()))
        r = dict(scene=sd.name, img1=files[a].name, img2=files[b].name, kp1=len(k1), kp2=len(k2), adjacent=int(b == a + 1),
                 match_float=len(fi), match_bin=len(bi), F_inl_float=vf['F'], F_inl_bin=vb['F'], H_inl_float=vf['H'], H_inl_bin=vb['H'],
                 same_matches=len(sf & sb), jaccard=len(sf & sb) / max(1, len(sf | sb)), ms_float=1e3 * tf, ms_bin=1e3 * tb)
        r['_vf'], r['_vb'], r['_idx'] = vf, vb, (a, b, fi, fj, bi, bj); scene_rows.append(r)
    ok = sorted((r for r in scene_rows if r['F_inl_float'] >= 20), key=lambda r: r['F_inl_float'])
    picks = [] if not ok else [ok[len(ok) // 4], ok[(9 * len(ok)) // 10 if len(ok) > 1 else 0]]
    for tag, r in zip(['hard', 'easy'], picks):
        a, b, fi, fj, bi, bj = r['_idx']; k1, k2 = feats[a][0], feats[b][0]
        mf = r['_vf'].get('Fmask', np.zeros(len(fi), bool)); mb = r['_vb'].get('Fmask', np.zeros(len(bi), bool))
        top = draw(imgs[a], imgs[b], k1[fi], k2[fj], mf, f'float 256 B/desc: {r["match_float"]} matches, {r["F_inl_float"]} inliers')
        bot = draw(imgs[a], imgs[b], k1[bi], k2[bj], mb, f'thermometer 56 B/desc: {r["match_bin"]} matches, {r["F_inl_bin"]} inliers')
        cv2.imwrite(str(OUT / 'figures' / f'{sd.name}_{tag}_{r["img1"]}_{r["img2"]}.jpg'), np.vstack([top, bot]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    for r in scene_rows: r.pop('_vf'); r.pop('_vb'); r.pop('_idx')
    rows += scene_rows
    print(sd.name, len(files), 'imgs', len(scene_rows), 'pairs', f'extract {ext_ms:.0f} ms/img', flush=True)

import pandas as pd
df = pd.DataFrame(rows); df.to_csv(OUT / 'real_pairs.csv', index=False)
g = df.groupby('scene').agg(pairs=('scene', 'size'), match_float=('match_float', 'mean'), match_bin=('match_bin', 'mean'), F_inl_float=('F_inl_float', 'mean'),
                            F_inl_bin=('F_inl_bin', 'mean'), jaccard=('jaccard', 'mean'), ms_float=('ms_float', 'median'), ms_bin=('ms_bin', 'median'),
                            ok_float=('F_inl_float', lambda s: int((s >= 15).sum())), ok_bin=('F_inl_bin', lambda s: int((s >= 15).sum()))).round(2)
g.to_csv(OUT / 'real_scenes.csv'); print(g.to_string())

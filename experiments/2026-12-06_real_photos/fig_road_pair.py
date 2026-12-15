"""Fig. 2 (report4): road scene, front view by day vs left view at night, float (left) vs 8-level thermometer (right),
MAGSAC-F inlier lines (at most 60, fixed seed). Same pipeline as real_photos.py / real_figs.py; only the pair differs.
usage: python fig_road_pair.py XFEAT_REPO EDGES.npz IMG1 IMG2 OUT.jpg"""
import sys, numpy as np, cv2, torch
from pathlib import Path
XR, EDGES, P1, P2, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
sys.path.insert(0, str(XR.resolve())); from modules.xfeat import XFeat
torch.set_num_threads(2); torch.manual_seed(20261011); model = XFeat(top_k=1000)
E = np.load(EDGES)['bins_8'].astype(np.float32); L = 8
def load(p, m=640):
    im = cv2.imread(str(p), cv2.IMREAD_COLOR); h, w = im.shape[:2]; s = min(1, m / max(h, w))
    return cv2.resize(im, (max(64, int(w * s) // 32 * 32), max(64, int(h * s) // 32 * 32)), interpolation=cv2.INTER_AREA)
def extract(im):
    t = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1)[None].float() / 255.
    with torch.inference_mode(): f = model.detectAndCompute(t, top_k=1000)[0]
    d = f['descriptors'].numpy().astype(np.float32); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12); return f['keypoints'].numpy().astype(np.float32), d
def thermo(d): c = (d[:, :, None] > E[None]).sum(-1); return (c[:, :, None] > np.arange(L - 1)).reshape(len(c), -1).astype(np.float32)
def mnn(D): r = D.argmin(1); c = D.argmin(0); i = np.flatnonzero(c[r] == np.arange(len(r))); return i, r[i]
def Fmask(p1, p2): F, m = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, 1.0, 0.999, 10000); return m.ravel().astype(bool)
def Hcount(p1, p2): H, m = cv2.findHomography(p1, p2, cv2.USAC_MAGSAC, 3.0); return int(m.sum())
def pair_canvas(im1, im2, p1, p2, mask, title):
    h = max(im1.shape[0], im2.shape[0]); c = np.zeros((h + 44, im1.shape[1] + im2.shape[1] + 8, 3), np.uint8)
    c[44:44 + im1.shape[0], :im1.shape[1]] = im1; c[44:44 + im2.shape[0], im1.shape[1] + 8:] = im2; off = im1.shape[1] + 8
    sel = np.flatnonzero(mask); sel = np.random.default_rng(0).choice(sel, min(len(sel), 60), replace=False)
    for (x1, y1), (x2, y2) in zip(p1[sel], p2[sel]): cv2.line(c, (int(x1), int(y1) + 44), (int(x2) + off, int(y2) + 44), (60, 230, 60), 2, cv2.LINE_AA)
    cv2.putText(c, title, (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA); return c
i1, i2 = load(P1), load(P2); (k1, d1), (k2, d2) = extract(i1), extract(i2)
fi, fj = mnn(-(d1 @ d2.T)); t1, t2 = thermo(d1), thermo(d2); bi, bj = mnn(t1 @ (1 - t2).T + (1 - t1) @ t2.T)
mf, mb = Fmask(k1[fi], k2[fj]), Fmask(k1[bi], k2[bj])
print('sizes', i1.shape, i2.shape, 'matches', len(fi), len(bi), 'F inliers', mf.sum(), mb.sum(), 'H inliers', Hcount(k1[fi], k2[fj]), Hcount(k1[bi], k2[bj]))
top = pair_canvas(i1, i2, k1[fi], k2[fj], mf, f'float, 256 B: {len(fi)} matches, {mf.sum()} inliers')
bot = pair_canvas(i1, i2, k1[bi], k2[bj], mb, f'thermometer, 56 B: {len(bi)} matches, {mb.sum()} inliers')
sep = np.full((top.shape[0], 24, 3), 255, np.uint8); cv2.imwrite(OUT, np.hstack([top, sep, bot]), [cv2.IMWRITE_JPEG_QUALITY, 92]); print('saved', OUT)

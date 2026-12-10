"""Figures for the real-photo case study. usage: python real_figs.py XFEAT_REPO EDGES.npz SCENE_DIR PAIRS_ATTR.csv OUT_DIR
 fig_real_pair.jpg : one day/night pair, float (left) vs 8-level thermometer (right), MAGSAC-F inlier lines (at most 60)
 fig_real_scatter.png : float vs thermometer inlier counts of all pairs, coloured by the number of changed factors"""
import sys, numpy as np, cv2, torch, pandas as pd
from pathlib import Path
XR, EDGES, SC, CSV, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]); OUT.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(XR.resolve())); from modules.xfeat import XFeat
torch.set_num_threads(2); torch.manual_seed(20261011); model = XFeat(top_k=1000)
E = np.load(EDGES)['bins_8'].astype(np.float32); L = 8
def load(p, m=640):
    im = cv2.imread(str(p)); h, w = im.shape[:2]; s = min(1, m / max(h, w)); return cv2.resize(im, (int(w * s) // 32 * 32, int(h * s) // 32 * 32), interpolation=cv2.INTER_AREA)
def extract(im):
    t = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1)[None].float() / 255.
    with torch.inference_mode(): f = model.detectAndCompute(t, top_k=1000)[0]
    d = f['descriptors'].numpy().astype(np.float32); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12); return f['keypoints'].numpy().astype(np.float32), d
def thermo(d): c = (d[:, :, None] > E[None]).sum(-1); return (c[:, :, None] > np.arange(L - 1)).reshape(len(c), -1).astype(np.float32)
def mnn(D): r = D.argmin(1); c = D.argmin(0); i = np.flatnonzero(c[r] == np.arange(len(r))); return i, r[i]
def Fmask(p1, p2):
    F, m = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, 1.0, 0.999, 10000); return m.ravel().astype(bool)
def pair_canvas(im1, im2, p1, p2, mask, title):
    c = np.zeros((im1.shape[0] + 44, im1.shape[1] + im2.shape[1] + 8, 3), np.uint8); c[44:, :im1.shape[1]] = im1; c[44:, im1.shape[1] + 8:] = im2; off = im1.shape[1] + 8
    sel = np.flatnonzero(mask); sel = np.random.default_rng(0).choice(sel, min(len(sel), 60), replace=False)
    for (x1, y1), (x2, y2) in zip(p1[sel], p2[sel]): cv2.line(c, (int(x1), int(y1) + 44), (int(x2) + off, int(y2) + 44), (60, 230, 60), 2, cv2.LINE_AA)
    cv2.putText(c, title, (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA); return c
a, b = 'front_1x_day_a', 'front_1x_night_a'
i1, i2 = load(SC / 'building' / f'{a}.jpg'), load(SC / 'building' / f'{b}.jpg'); (k1, d1), (k2, d2) = extract(i1), extract(i2)
fi, fj = mnn(-(d1 @ d2.T)); t1, t2 = thermo(d1), thermo(d2); bi, bj = mnn(t1 @ (1 - t2).T + (1 - t1) @ t2.T)
mf, mb = Fmask(k1[fi], k2[fj]), Fmask(k1[bi], k2[bj]); print('pair', a, b, 'float F inliers', mf.sum(), 'thermo', mb.sum(), 'matches', len(fi), len(bi))
top = pair_canvas(i1, i2, k1[fi], k2[fj], mf, f'float, 256 B: {len(fi)} matches, {mf.sum()} inliers'); bot = pair_canvas(i1, i2, k1[bi], k2[bj], mb, f'thermometer, 56 B: {len(bi)} matches, {mb.sum()} inliers')
sep = np.full((top.shape[0], 24, 3), 255, np.uint8); cv2.imwrite(str(OUT / 'fig_real_pair.jpg'), np.hstack([top, sep, bot]), [cv2.IMWRITE_JPEG_QUALITY, 92])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400, 'pdf.fonttype': 42})
df = pd.read_csv(CSV); cols = {1: '#c6dbef', 2: '#6baed6', 3: '#2171b5', 4: '#08306b'}
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.25), constrained_layout=True)
for ax, (cf, cb, name, thr, letter) in zip(axs, [('F_inl_float', 'F_inl_bin', 'MAGSAC F inliers', 15, 'a'), ('H_inl_float', 'H_inl_bin', 'MAGSAC H inliers', 15, 'b')]):
    for n in (1, 2, 3, 4):
        s = df[df.nchg == n]; ax.scatter(s[cf], s[cb], s=9, color=cols[n], edgecolor='k', linewidth=.25, label=f'{n} ({len(s)})', zorder=3)
    lo, hi = 4, 450; ax.plot([lo, hi], [lo, hi], color='#777777', lw=.7, zorder=1); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xticks([10, 100]); ax.set_xticklabels(['10', '100']); ax.set_yticks([10, 100]); ax.set_yticklabels(['10', '100']); ax.minorticks_off()
    ax.set_xlabel(f'Float: {name}'); ax.text(-0.28, 1.04, letter, transform=ax.transAxes, fontweight='bold', fontsize=9)
axs[0].set_ylabel('Thermometer'); axs[0].set_ylabel('Thermometer')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, title='Factors changed (number of pairs)', title_fontsize=7, frameon=False, loc='outside lower center', ncol=4, handletextpad=.1, columnspacing=1.0)
fig.savefig(OUT / 'fig_real_scatter.png'); print('saved')

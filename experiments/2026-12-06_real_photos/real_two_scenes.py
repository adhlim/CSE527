"""Two-scene analysis: attributes per pair, condition table, bootstrap, scatter figure.
Usage: python real_two_scenes.py REAL_PAIRS.csv OUT_DIR
(real_pairs.csv comes from real_photos.py run on a PHOTO_ROOT with one sub-folder per scene;
photo names: {view}_{1x|0.5x}_{day|night}_{a|tilt}.jpg, view in front/side (building) or front/left/right (road))
The road scene's right-view pairs with front/left share no scene and are treated as a chance-level control."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
d = pd.read_csv(sys.argv[1]); out = sys.argv[2]
def parse(n): v, s, l, t = n[:-4].split('_'); return dict(view=v, scale=s, light=l, tilt=t)
for k in (1, 2):
    p = d['img%d' % k].map(parse).apply(pd.Series)
    for c in p: d[c + str(k)] = p[c]
for c in ['view', 'scale', 'light', 'tilt']: d['d_' + c] = (d[c + '1'] != d[c + '2']).astype(int)
d['nchg'] = d[[f'd_{c}' for c in ['view', 'scale', 'light', 'tilt']]].sum(axis=1)
d['vp'] = d.apply(lambda r: ''.join(sorted([r.view1[0], r.view2[0]])), axis=1)
d['noov'] = ((d.scene == 'road') & d.vp.isin(['fr', 'lr'])).astype(int)
d.to_csv(f'{out}/real_pairs_attr.csv', index=False)
ov, no = d[d.noov == 0], d[d.noov == 1]
rng = np.random.default_rng(1)
def boot(g, fa, fb, B=5000):
    a, b = g[fa].values, g[fb].values; n = len(a)
    x = [b[i].sum() / a[i].sum() for i in (rng.integers(0, n, n) for _ in range(B))]
    return np.percentile(x, [2.5, 97.5]).round(3), round(b.sum() / a.sum(), 3)
for nm, g in [('overlap', ov), ('building', d[d.scene == 'building']), ('road, same view', d[(d.scene == 'road') & (d.d_view == 0)])]:
    print(nm, len(g), 'F', boot(g, 'F_inl_float', 'F_inl_bin'), 'H', boot(g, 'H_inl_float', 'H_inl_bin'),
          'H>=15', int((g.H_inl_float >= 15).sum()), int((g.H_inl_bin >= 15).sum()))
print('no overlap: F', no.F_inl_float.mean().round(1), no.F_inl_bin.mean().round(1), 'max', no.F_inl_float.max(), no.F_inl_bin.max())
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 8,
                     'legend.title_fontsize': 8, 'savefig.dpi': 400, 'axes.spines.top': False, 'axes.spines.right': False})
cols = {1: '#c6dbef', 2: '#6baed6', 3: '#2171b5', 4: '#08306b'}
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.9))
for ax, (a, b, lab) in zip(axs, [('F_inl_float', 'F_inl_bin', 'F'), ('H_inl_float', 'H_inl_bin', 'H')]):
    ax.scatter(no[a], no[b], s=9, facecolor='none', edgecolor='0.5', lw=0.5, zorder=3)
    for k in (4, 3, 2, 1):
        g = ov[ov.nchg == k]; ax.scatter(g[a], g[b], s=10, c=cols[k], edgecolor='k', lw=0.25, alpha=0.9, zorder=1 + (5 - k) * 0.1)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(4, 450); ax.set_ylim(4, 450)
    ax.plot([4, 450], [4, 450], color='0.45', lw=0.8, zorder=0)
    ax.set_xticks([10, 100]); ax.set_xticklabels(['10', '100']); ax.set_yticks([10, 100]); ax.set_yticklabels(['10', '100'])
    ax.minorticks_off(); ax.set_xlabel(f'Float: {lab} inliers')
axs[0].set_ylabel('Thermometer')
axs[0].text(-0.42, 1.03, 'a', transform=axs[0].transAxes, fontweight='bold', fontsize=10)
axs[1].text(-0.2, 1.03, 'b', transform=axs[1].transAxes, fontweight='bold', fontsize=10)
h = [Line2D([], [], marker='o', ls='', mfc=cols[k], mec='k', mew=0.3, ms=4, label=f'{k} ({(ov.nchg == k).sum()})') for k in (1, 2, 3, 4)]
h.append(Line2D([], [], marker='o', ls='', mfc='none', mec='0.5', mew=0.5, ms=4, label=f'no overlap ({len(no)})'))
fig.subplots_adjust(bottom=0.42, wspace=0.4, top=0.93)
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, title='Factors changed (number of pairs)',
           handletextpad=0.2, columnspacing=0.8, bbox_to_anchor=(0.5, -0.02))
fig.savefig(f'{out}/fig_real_scatter.png', bbox_inches='tight')

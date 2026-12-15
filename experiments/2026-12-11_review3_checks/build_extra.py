"""Build frozen_extra.npz (frozen_configs.npz + t_quantile_4) and check that X1, X2, C6, C9 reproduce the
HPatches / COCO validation numbers of the earlier experiments before anything runs on MegaDepth.
usage: python build_extra.py CSE527_ROOT"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1]); HERE = Path(__file__).resolve().parent; M = ROOT / 'experiments/2026-11-14_megadepth1500'
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(M / 'inputs' / 'orig_code'))
import md_configs_extra as mc, features as f
CAL = np.load(ROOT / 'data/2026-10-14_regen_cache/coco/calibration.npy').astype(np.float32)
P = dict(mc.load(M / 'frozen_configs.npz'))
e = P['e_quantile_4']; L = 4; c = mc.codes(CAL, e); t = np.zeros((64, L), np.float32)
for d in range(64):   # same rule as build_frozen.table: calibration mean per bin, midpoint of its thresholds if empty
    n = np.bincount(c[:, d], minlength=L); s = np.bincount(c[:, d], weights=CAL[:, d], minlength=L)
    mids = np.concatenate([[e[d][0]], (e[d][:-1] + e[d][1:]) / 2, [e[d][-1]]]); t[d] = np.where(n > 0, s / np.maximum(n, 1), mids)
P['t_quantile_4'] = t; np.savez(HERE / 'frozen_extra.npz', **P)
sha = hashlib.sha256((HERE / 'frozen_extra.npz').read_bytes()).hexdigest(); print('frozen_extra.npz sha256', sha)
EXPECT = {'C6': (57.59, 66.84), 'C9': (59.10, 69.54), 'X1': (57.38, 66.51), 'X2': (57.28, 68.34)}
P = mc.load(HERE / 'frozen_extra.npz'); out = {}; ok = True
for label, path in [('HPatches', ROOT / 'data/2026-10-14_regen_cache/hpatches_cache/hpatches_pairs.npz'), ('COCO', ROOT / 'data/2026-10-14_regen_cache/coco/test_pairs.npz')]:
    tot = {k: [0, 0] for k in mc.CONFIGS}
    for p in f.read_pair_cache(path):
        for k in mc.CONFIGS:
            i, j = mc.match(k, P, p['d1'], p['d2']); err = np.linalg.norm(f.project(p['k1'][i], p['H']) - p['k2'][j], axis=1)
            tot[k][0] += len(i); tot[k][1] += int((err < 3).sum())
    for k in mc.CONFIGS:
        v = 100 * tot[k][1] / tot[k][0]; exp = EXPECT[k][0 if label == 'HPatches' else 1]; good = abs(v - exp) < 0.02; ok &= good
        out[f'{k}_{label}'] = v; print(f"{label:9s} {k} got {v:6.2f} expected {exp:6.2f} {'OK' if good else 'DIFF'}", flush=True)
(HERE / 'config_check_extra.json').write_text(json.dumps(dict(sha256=sha, precision_3px=out, all_ok=bool(ok)), indent=1))
print('ALL OK' if ok else 'SOME DIFF')

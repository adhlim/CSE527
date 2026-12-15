"""Rebuilds inputs/hpatches_pairs_subset.npz (every 14th HPatches pair of the 2026-10-14 XFeat cache; 42 pairs, 21 illumination).
usage: python make_subset.py ../../data/2026-10-14_regen_cache ../2026-11-08_fair_speed/inputs/orig_code"""
import sys, numpy as np
sys.path.insert(0, sys.argv[2]); import features as f
sel = f.read_pair_cache(sys.argv[1] + '/hpatches_cache/hpatches_pairs.npz')[::14]; out = {'count': len(sel)}
for i, p in enumerate(sel):
    for k in ('name', 'd1', 'd2', 'k1', 'k2', 'H'): out[f'{i}_{k}'] = p[k]
np.savez('inputs/hpatches_pairs_subset.npz', **out); print(len(sel))

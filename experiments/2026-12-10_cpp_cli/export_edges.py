"""fixed_quantile_edges.npz (key bins_8, shape (64, 7)) -> raw float32 (7, 64) for dmatch.
usage: python export_edges.py fixed_quantile_edges.npz OUT.f32"""
import sys, numpy as np
E = np.load(sys.argv[1])['bins_8'].astype(np.float32); E.T.copy().tofile(sys.argv[2]); print(E.shape, '->', sys.argv[2])

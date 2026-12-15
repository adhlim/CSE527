"""POST-HOC (not pre-registered; added after the report3 review, 2026-12-11).
16-byte comparison of scalar 2-bit vs PCA 32-D x 4-bit with threshold rule AND distance held fixed.
C6 and C9 are the pre-registered configurations, re-run in the same pass as a determinism check.
  X1: 64-D, 4 levels, quantile, reconstruction cosine      (same rule + distance as C9)
  X2: PCA 32-D, 16 levels, quantile, index-L2              (same rule + distance as C6)
Parameters: frozen_extra.npz = frozen_configs.npz + t_quantile_4 (built by build_extra.py from the COCO calibration set).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '2026-11-14_megadepth1500'))
import md_configs as base
from md_configs import load, codes, unit, mnn, l2  # noqa: F401

CONFIGS = {'C6': base.CONFIGS['C6'], 'C9': base.CONFIGS['C9'],
           'X1': ('64-D, 4 levels, quantile, reconstruction cosine', 16),
           'X2': ('PCA 32-D, 16 levels, quantile, index-L2', 16)}


def match(cid, P, a, b):
    a = base.np.ascontiguousarray(a, base.np.float32); b = base.np.ascontiguousarray(b, base.np.float32)
    if cid == 'X1': return base._recon(a, b, P['e_quantile_4'], P['t_quantile_4'])
    if cid == 'X2':
        W = P['W_pca32']; return base._idx((a - P['mean']) @ W, (b - P['mean']) @ W, P['e_pca32_16'], 'l2')
    return base.match(cid, P, a, b)

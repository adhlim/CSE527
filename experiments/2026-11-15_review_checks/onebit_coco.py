"""1-bit scalar codes (64-D, 8 bytes) on the COCO synthetic validation pairs; same rules as new_checks.py."""
import sys, numpy as np
from pathlib import Path
CACHE, ORIG = map(Path, sys.argv[1:3]); sys.path.insert(0, str(ORIG)); import features as f
CAL = np.load(CACHE/'coco'/'calibration.npy').astype(np.float32)
def mnn_from(D):
    r=D.argmin(1); c=D.argmin(0); i=np.flatnonzero(c[r]==np.arange(len(r))); return i, r[i]
E={'quantile':np.quantile(CAL,0.5,axis=0),'uniform':(CAL.min(0)+CAL.max(0))/2}
for k,e in E.items():
    m=c=0
    for p in f.read_pair_cache(CACHE/'coco'/'test_pairs.npz'):
        a=(p['d1']>e).astype(np.float32); b=(p['d2']>e).astype(np.float32)
        D=a.sum(1)[:,None]+b.sum(1)[None]-2*a@b.T          # Hamming distance, exact in float32
        i,j=mnn_from(D); err=np.linalg.norm(f.project(p['k1'][i],p['H'])-p['k2'][j],axis=1); m+=len(i); c+=int((err<3).sum())
    print('COCO 1bit',k,m,c,round(100*c/m,2))

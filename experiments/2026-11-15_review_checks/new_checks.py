"""2026-11-15 review checks that need new matching runs (HPatches validation, frozen XFeat cache).
FIXED  : 2026-10-14 XFeat cache, exact MNN, 3 px homography metric, code rule (count of x > edge) as in 2026-11-08_accuracy_matrix.
CHANGED:
 (tie)   keypoint order of both images permuted (seeds 1, 2) vs original order; also the share of query rows whose
         minimum distance is attained by more than one database row.
 (1bit)  64-D, 2 levels (8 bytes): quantile (= per-dimension median) and uniform thresholds.
 (calib) thresholds / PCA fitted on parts of the calibration descriptors (stored in image order, ~998 per image):
         first 1/16 (~12 images), first 1/4 (~48), first half and second half (~96 each), all (192).
usage: python new_checks.py CACHE_DIR ORIG_CODE_DIR OUT_DIR START END
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
CACHE, ORIG, OUT = map(Path, sys.argv[1:4]); START, END = int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, str(ORIG)); import features as f
CAL = np.load(CACHE/'coco'/'calibration.npy').astype(np.float32); N = len(CAL)
def unit(x): return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def mnn_from(D):
    r=D.argmin(1); c=D.argmin(0); i=np.flatnonzero(c[r]==np.arange(len(r))); return i, r[i]
def edges(z,L,st):
    if st=='quantile': return np.quantile(z,np.arange(1,L)/L,axis=0).T.astype(np.float32)
    lo,hi=(z.min(0),z.max(0)) if st=='uniform' else (np.percentile(z,0.1,axis=0),np.percentile(z,99.9,axis=0))
    return (lo[:,None]+(hi-lo)[:,None]*(np.arange(1,L)/L)[None]).astype(np.float32)
def codes(z,e):
    out=np.empty(z.shape,np.uint8)
    for d in range(z.shape[1]): out[:,d]=np.searchsorted(e[d],z[:,d],side='left')
    return out
def table(z,e,L):
    c=codes(z,e); t=np.zeros((z.shape[1],L),np.float32)
    for d in range(z.shape[1]):
        n=np.bincount(c[:,d],minlength=L); s=np.bincount(c[:,d],weights=z[:,d],minlength=L)
        mids=np.concatenate([[e[d][0]],(e[d][:-1]+e[d][1:])/2,[e[d][-1]]]); t[d]=np.where(n>0,s/np.maximum(n,1),mids)
    return t
def dL1(ca,cb):
    D=np.zeros((len(ca),len(cb)),np.int32); a=ca.astype(np.int16); b=cb.astype(np.int16)
    for d in range(ca.shape[1]): D+=np.abs(a[:,d][:,None]-b[:,d][None])
    return D
def dL2(ca,cb):
    fa,fb=ca.astype(np.float32),cb.astype(np.float32); return (fa*fa).sum(1)[:,None]+(fb*fb).sum(1)[None]-2*fa@fb.T
def pca(X,m):
    mu=X.mean(0); w,V=np.linalg.eigh((X-mu).T@(X-mu)/len(X)); return mu,V[:,np.argsort(w)[::-1][:m]].astype(np.float32)
PARTS={'first_1/16':slice(0,N//16),'first_1/4':slice(0,N//4),'first_half':slice(0,N//2),'second_half':slice(N//2,N),'all':slice(0,N)}
FIT={}
for k,sl in PARTS.items():
    X=CAL[sl]; mu,V=pca(X,32); z=(X-mu)@V; eq=edges(z,16,'quantile')
    FIT[k]=dict(q4=edges(X,4,'quantile'),p16=edges(X,16,'percentile'),mu=mu,V=V,eq=eq,t=table(z,eq,16),n=len(X))
E1={'quantile':edges(CAL,2,'quantile'),'uniform':edges(CAL,2,'uniform')}; T1={k:table(CAL,e,2) for k,e in E1.items()}
ETIE={('quantile',4):edges(CAL,4,'quantile'),('quantile',8):edges(CAL,8,'quantile'),('uniform',4):edges(CAL,4,'uniform'),('quantile',2):E1['quantile']}
pairs=f.read_pair_cache(CACHE/'hpatches_cache'/'hpatches_pairs.npz')[START:END]; rows=[]; t0=time.time()
for ix,p in enumerate(pairs):
    a=np.ascontiguousarray(p['d1'],np.float32); b=np.ascontiguousarray(p['d2'],np.float32); k1,k2,H=p['k1'],p['k2'],p['H']
    def rec(check,config,ij,k1=k1,k2=k2,**kw):
        i,j=ij; err=np.linalg.norm(f.project(k1[i],H)-k2[j],axis=1)
        rows.append(dict(check=check,pair=p['name'],config=config,mutual=len(i),correct_3px=int((err<3).sum()),**kw))
    # calibration size
    for k,F in FIT.items():
        rec('calib',f'scalar 2bit quantile L2|{k}',mnn_from(dL2(codes(a,F['q4']),codes(b,F['q4']))))
        rec('calib',f'scalar 4bit percentile L2|{k}',mnn_from(dL2(codes(a,F['p16']),codes(b,F['p16']))))
        ca,cb=codes((a-F['mu'])@F['V'],F['eq']),codes((b-F['mu'])@F['V'],F['eq']); ar=np.arange(32)[None]
        rec('calib',f'PCA32 4bit quantile recon|{k}',mnn_from(-(unit(F['t'][ar,ca])@unit(F['t'][ar,cb]).T)))
    # 1 bit
    for k,e in E1.items():
        ca,cb=codes(a,e),codes(b,e); ar=np.arange(64)[None]
        rec('1bit',f'scalar 1bit {k} hamming',mnn_from(dL1(ca,cb)))
        rec('1bit',f'scalar 1bit {k} recon',mnn_from(-(unit(T1[k][ar,ca])@unit(T1[k][ar,cb]).T)))
    # ties
    for (st,L),e in ETIE.items():
        ca,cb=codes(a,e),codes(b,e)
        for dist,fn in (('L1',dL1),('L2',dL2)):
            if L==2 and dist=='L2': continue
            D=fn(ca,cb); tie=float(((D==D.min(1,keepdims=True)).sum(1)>1).mean())
            rec('tie',f'{st} {L}lv {dist}|order0',mnn_from(D),tie_rows=tie)
            for s in (1,2):
                rng=np.random.default_rng(1000*s+ix+START); pa,pb=rng.permutation(len(a)),rng.permutation(len(b))
                rec('tie',f'{st} {L}lv {dist}|perm{s}',mnn_from(D[pa][:,pb]),k1=k1[pa],k2=k2[pb])
    if ix%50==0: print(ix+1,len(pairs),round(time.time()-t0),'s',flush=True)
pd.DataFrame(rows).to_csv(OUT/f'new_checks_{START:04d}.csv.gz',index=False); print('done',round(time.time()-t0),'s')

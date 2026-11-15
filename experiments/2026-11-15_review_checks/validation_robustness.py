"""2026-11-15 review checks (no new matching runs): re-reads per-pair validation files of earlier experiments.
For key configurations on HPatches: pooled precision, mean of per-pair precision, illumination / viewpoint split,
mutual and correct counts, and a paired bootstrap over SEQUENCES (116) for key differences of pooled precision.
Usage: python validation_robustness.py   (run from this folder)
"""
import pandas as pd, numpy as np, glob
E='..'
def rd(pat): return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pat))], ignore_index=True)
am=rd(f'{E}/2026-11-08_accuracy_matrix/results/per_pair.csv.gz'); am=am[am.dataset=='HPatches']
dr=rd(f'{E}/2026-11-14_dim_reduction/results/per_pair_hpatches_*.csv.gz')
pq=rd(f'{E}/2026-11-14_product_quantization/results/per_pair_hpatches_*.csv.gz')
lp=rd(f'{E}/2026-11-14_learned_projection/results/validation_per_pair.csv.gz'); lp=lp[lp.dataset=='HPatches']
lt=rd(f'{E}/2026-11-14_learned_thresholds/results/validation_per_pair.csv.gz'); lt=lt[lt.dataset=='HPatches']
def A(s,L,d): return am[(am.strategy==s)&(am.levels==L)&(am.distance==d)]
def D(m,dims,L,s,d): return dr[(dr.method==m)&(dr.dims==dims)&(dr.levels==L)&(dr.strategy==s)&(dr.distance==d)]
def P(rot,M,d): return pq[(pq.rotation==rot)&(pq.M==M)&(pq.K==256)&(pq.distance==d)]
def LP(c,d): return lp[(lp.config==c)&(lp.distance==d)]
def LT(c,d): return lt[(lt.config==c)&(lt.distance==d)]
print('PQ distances:',sorted(pq.distance.unique()))
C={ 'float 256B':A('float',0,'cosine'),
 'scalar 2bit uniform L2 16B':A('uniform',4,'idx_L2'),
 'scalar 2bit quantile L2 16B':A('quantile',4,'idx_L2'),
 'scalar 2bit learned thr L2 16B':LT('learned:L4_l2_tau0.03_lr0.002_s0','idx_L2'),
 'scalar 3bit quantile L1 24B':A('quantile',8,'idx_L1'),
 'scalar 3bit quantile L2 24B':A('quantile',8,'idx_L2'),
 'scalar 3bit quantile recon 24B':A('quantile',8,'recon_cos'),
 'scalar 4bit percentile L2 32B':A('percentile',16,'idx_L2'),
 'PCA32 4bit quantile recon 16B':D('pca',32,16,'quantile','recon_cos'),
 'PCA32 4bit quantile L2 16B':D('pca',32,16,'quantile','idx_L2'),
 'PCA32 4bit percentile L2 16B':D('pca',32,16,'percentile','idx_L2'),
 'GFR32 4bit quantile recon 16B':D('gfr',32,16,'quantile','recon_cos'),
 'PQ pca-rot M16 16B':P('pca64',16,'sdc_l2') if 'sdc_l2' in set(pq.distance) else P('pca64',16,'sdc_cos'),
 'PQ no-rot M16 16B':P('none',16,'sdc_l2') if 'sdc_l2' in set(pq.distance) else P('none',16,'sdc_cos'),
 'learned thr only 32D 4bit L2 16B':LP('learned:m32_L16_edges_lrw0.001_s0','idx_L2'),
 'learned thr only 32D 4bit recon 16B':LP('learned:m32_L16_edges_lrw0.001_s0','recon_cos'),
 'learned proj 32D 4bit L2 16B':LP('learned:m32_L16_both_lrw0.001_s0','idx_L2'),
 'learned proj 32D 4bit recon 16B':LP('learned:m32_L16_both_lrw0.001_s0','recon_cos'),
}
rows=[]; T={}
for k,d in C.items():
    d=d.drop_duplicates('pair').set_index('pair').sort_index(); assert len(d)==580,(k,len(d)); T[k]=d
    cat=d.index.str[0]
    pp=(d.correct_3px/d.mutual.clip(lower=1))
    f=lambda m: 100*d.correct_3px[m].sum()/d.mutual[m].sum()
    rows.append(dict(config=k,mutual=int(d.mutual.sum()),correct=int(d.correct_3px.sum()),pooled=round(100*d.correct_3px.sum()/d.mutual.sum(),2),
        per_pair_mean=round(100*pp.mean(),2),illumination=round(f(cat=='i'),2),viewpoint=round(f(cat=='v'),2)))
R=pd.DataFrame(rows); R.to_csv('results/hpatches_key_configs.csv',index=False); print(R.to_string(index=False))
seq=np.array([p.split('/')[0] for p in T['float 256B'].index]); useq=np.unique(seq); rng=np.random.default_rng(0)
groups={s:np.where(seq==s)[0] for s in useq}
B=2000; picks=[np.concatenate([groups[s] for s in rng.choice(useq,len(useq))]) for _ in range(B)]
def boot(a,b):
    ca,ma,cb,mb=[T[x][c].values for x,c in ((a,'correct_3px'),(a,'mutual'),(b,'correct_3px'),(b,'mutual'))]
    d=np.array([100*(ca[i].sum()/ma[i].sum()-cb[i].sum()/mb[i].sum()) for i in picks])
    obs=100*(ca.sum()/ma.sum()-cb.sum()/mb.sum()); cd=np.array([ca[i].sum()-cb[i].sum() for i in picks])
    return dict(a=a,b=b,diff_pooled=round(obs,2),ci_low=round(np.percentile(d,2.5),2),ci_high=round(np.percentile(d,97.5),2),
                diff_correct=int(ca.sum()-cb.sum()),correct_ci_low=int(np.percentile(cd,2.5)),correct_ci_high=int(np.percentile(cd,97.5)))
K=list(C)
pairs=[('scalar 2bit quantile L2 16B','scalar 2bit uniform L2 16B'),('scalar 2bit learned thr L2 16B','scalar 2bit quantile L2 16B'),
 ('scalar 3bit quantile L2 24B','scalar 3bit quantile L1 24B'),('scalar 3bit quantile recon 24B','scalar 3bit quantile L1 24B'),
 ('scalar 4bit percentile L2 32B','float 256B'),
 ('PCA32 4bit quantile recon 16B','scalar 2bit quantile L2 16B'),('GFR32 4bit quantile recon 16B','PCA32 4bit quantile recon 16B'),
 ('PQ pca-rot M16 16B','PCA32 4bit quantile recon 16B'),('PQ pca-rot M16 16B','PQ no-rot M16 16B'),
 ('learned thr only 32D 4bit L2 16B','PCA32 4bit quantile L2 16B'),('learned proj 32D 4bit L2 16B','PCA32 4bit quantile L2 16B'),
 ('learned thr only 32D 4bit L2 16B','PCA32 4bit percentile L2 16B'),
 ('learned thr only 32D 4bit recon 16B','PCA32 4bit quantile recon 16B'),('learned proj 32D 4bit recon 16B','PCA32 4bit quantile recon 16B'),
 ('learned proj 32D 4bit L2 16B','PCA32 4bit quantile recon 16B'),('learned thr only 32D 4bit L2 16B','PCA32 4bit quantile recon 16B')]
Bt=pd.DataFrame([boot(a,b) for a,b in pairs]); Bt.to_csv('results/hpatches_paired_bootstrap.csv',index=False)
pd.set_option('display.width',250); print(Bt.to_string(index=False))

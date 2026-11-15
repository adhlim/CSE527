"""POST-HOC analysis (NOT pre-registered). Uses only results_colab/pairs_*.csv.
1) paired bootstrap over image pairs for differences of seed-mean AUC@10
2) per-scene AUC@10
Usage: python posthoc/posthoc_paired.py results_colab posthoc
"""
import csv, sys, numpy as np
sys.path.insert(0, '.')
from md_pose import error_auc
src, out = sys.argv[1], sys.argv[2]
CFG = [f'C{i}' for i in range(15)]
def load(s, c):
    d = list(csv.DictReader(open(f'{src}/pairs_{s}_{c}.csv')))
    e = np.array([[float(r[f'err_s{k}']) for k in range(5)] for r in d])
    return e, np.array([r['scene'] for r in d]), np.array([int(r['pair_id']) for r in d])
def auc10(e):  # e: (n,5) -> seed-mean AUC@10 in percent
    return 100 * np.mean([error_auc(e[:, k], [10])['auc@10'] for k in range(e.shape[1])])
DIFFS = [('P1','C1','C0'),('P2','C2','C0'),('P3','C6','C7'),('P4a','C4','C3'),('P4b','C5','C3'),('P5','C8','C6'),
         ('P6','C9','C6'),('P7','C10','C9'),('P8','C12','C9'),('P9','C13','C9'),('P10','C14','C2'),('extra','C9','C0'),('extra','C11','C4')]
rng = np.random.default_rng(0); B = 1000
rows = []; scene_rows = []
for s in 'AB':
    E = {}; 
    for c in CFG:
        E[c], scene, pid = load(s, c)
        if c != 'C0': assert (pid == pid0).all()
        else: pid0 = pid
    n = len(pid0); idx = rng.integers(0, n, size=(B, n))
    boot = {c: np.array([auc10(E[c][i]) for i in idx]) for c in CFG}
    for name, a, b in DIFFS:
        d = boot[a] - boot[b]; obs = auc10(E[a]) - auc10(E[b])
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append([s, name, f'{a}-{b}', round(obs, 2), round(lo, 2), round(hi, 2), round(float((d > 0).mean()), 3)])
    for c in CFG:
        r = [s, c, round(auc10(E[c]), 2)]
        for sc in sorted(set(scene)): r += [int((scene == sc).sum()), round(auc10(E[c][scene == sc]), 2)]
        scene_rows.append(r)
with open(f'{out}/paired_bootstrap.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['setting','prediction','difference','observed','ci95_low','ci95_high','frac_boot_positive']); w.writerows(rows)
with open(f'{out}/per_scene.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['setting','config','auc10_all','n_0015','auc10_0015','n_0022','auc10_0022']); w.writerows(scene_rows)
for r in rows: print(*r)
for r in scene_rows: print(*r)

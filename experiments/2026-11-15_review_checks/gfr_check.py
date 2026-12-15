"""2026-11-15 GFR degree-2 check on synthetic data with a KNOWN degree-2 multilinear dependence.
The gfr() function is taken unchanged from ../2026-11-14_dim_reduction/fit_projections.py (source extracted with ast).

Data: k independent zero-mean latent variables z_1..z_k (uniform, distinct variances), all k(k-1)/2 products z_i*z_j
(smaller variance), mixed by a random orthogonal matrix, plus small Gaussian noise. D = k + k(k-1)/2.
Expected if the degree-2 path is correct: after k steps GFR has explained the products as functions of the selected
coordinates, so its residual variance drops to the noise level; PCA after k components still leaves the product variance.
usage: python gfr_check.py
"""
import ast, json, numpy as np
src = open('../2026-11-14_dim_reduction/fit_projections.py').read()
ns = {'np': np}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ('gfr', '_proj', 'pca'): exec(compile(ast.Module([node], []), 'fit_projections.py', 'exec'), ns)
gfr, pca = ns['gfr'], ns['pca']
out = {}
for k, seed in ((4, 0), (6, 1), (8, 2)):
    rng = np.random.default_rng(seed); N = 50000
    scale = np.linspace(3.0, 1.5, k); Z = rng.uniform(-1, 1, (N, k)) * np.sqrt(3) * scale      # std = scale
    P = np.stack([Z[:, i] * Z[:, j] / (scale[i] * scale[j]) for i in range(k) for j in range(i)], 1) * 0.5   # std 0.5
    D = k + P.shape[1]; R = np.linalg.qr(rng.normal(size=(D, D)))[0]
    X = np.concatenate([Z, P], 1) @ R + 1e-3 * rng.normal(size=(N, D)); X -= X.mean(0)
    tot = (X ** 2).sum() / N
    V2, resid2, nfun, dropped = gfr(X, k + 2, degree=2); V1, resid1, _, _ = gfr(X, k + 2, degree=1)
    Vp, wp = pca(X)
    def angle(A, B): return float(np.degrees(np.arccos(np.clip(np.linalg.svd(A.T @ B, compute_uv=False).min(), -1, 1))))
    latent_dirs = R[:k].T                                     # true latent subspace in data space
    out[f'k={k}, D={D}'] = dict(
        product_variance_fraction=float((P ** 2).sum() / N / tot),
        residual_fraction_after_k_steps=dict(gfr_degree2=float(resid2[k] / tot), gfr_degree1=float(resid1[k] / tot), pca=float(wp[k:].sum() / tot)),
        gfr_first_k_directions_vs_true_latent_subspace_deg=angle(V2[:, :k], latent_dirs),
        degree1_vs_pca_subspace_deg=angle(V1[:, :k], Vp[:, :k]), functions_used=int(nfun), dropped=int(dropped))
print(json.dumps(out, indent=1)); open('results/gfr_synthetic_check.json', 'w').write(json.dumps(out, indent=1))

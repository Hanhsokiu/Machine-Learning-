"""C4: thoi gian va sai so cua SVD day du, SVD ngau nhien (q = 0,1,2) va lap luy thua
tren ma tran 10^4 x 10^3 voi pho suy giam nhanh (sigma_i = 0.8^(i-1)) va cham (sigma_i = i^-0.5).
Bao cao trung binh +/- do lech chuan tren 5 hat giong.
"""
import time
import numpy as np

from lowrank import randomized_svd, top_k_power

m, n, k, SEEDS = 10_000, 1_000, 20, range(5)


def make(decay, rng):
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    i = np.arange(1, n + 1)
    s = 0.8 ** (i - 1) if decay == "nhanh" else i ** -0.5
    return (U * s) @ V.T, s


def err(A, U, s, Vt):
    return np.linalg.norm(A - (U * s) @ Vt, 2)


for decay in ("nhanh", "cham"):
    res = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        A, s_true = make(decay, rng)
        opt = s_true[k]  # sigma_{k+1}: sai so toi uu (Eckart-Young, chuan pho)
        methods = {
            "SVD day du": lambda: (lambda U, s, Vt: (U[:, :k], s[:k], Vt[:k]))(*np.linalg.svd(A, full_matrices=False)),
            "rSVD q=0": lambda: randomized_svd(A, k, n_iter=0, rng=seed),
            "rSVD q=1": lambda: randomized_svd(A, k, n_iter=1, rng=seed),
            "rSVD q=2": lambda: randomized_svd(A, k, n_iter=2, rng=seed),
            "lap luy thua": lambda: (lambda s, Vt: (A @ Vt.T / s, s, Vt))(*top_k_power(A, k, n_iter=300, tol=1e-8, rng=seed)),
        }
        for name, f in methods.items():
            t0 = time.perf_counter(); out = f(); dt = time.perf_counter() - t0
            res.setdefault(name, []).append((dt, err(A, *out) / opt))
    print(f"\nPho suy giam {decay}  (sai so tuong doi = ||A - A_k|| / sigma_(k+1), toi uu = 1)")
    for name, v in res.items():
        v = np.array(v)
        print(f"  {name:13s} thoi gian {v[:,0].mean():7.3f} +/- {v[:,0].std():.3f} s   "
              f"sai so {v[:,1].mean():.4f} +/- {v[:,1].std():.4f}")

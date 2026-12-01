"""C3: phan phoi ty so meo ||f(u)-f(v)||^2 / ||u-v||^2 theo k, n = 1000 diem trong R^10000.

Ghi chu bo nho: R co kich thuoc k x 10000; voi k <= 2000 chiem <= 160 MB (float64).
Ta lay mau 20 000 cap ngau nhien thay vi ca ~5e5 cap de nhanh; dat ALL_PAIRS=True neu muon du.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED, n, D, eps = 0, 1000, 10_000, 0.2
ALL_PAIRS = False
rng = np.random.default_rng(SEED)
X = rng.standard_normal((n, D)).astype(np.float32)

if ALL_PAIRS:
    I, J = np.triu_indices(n, 1)
else:
    I = rng.integers(0, n, 20000); J = rng.integers(0, n, 20000); m = I != J; I, J = I[m], J[m]
def pair_sqdist(Z, I, J, chunk=5000):  # theo khoi de tiet kiem bo nho
    return np.concatenate([np.sum((Z[I[i:i + chunk]] - Z[J[i:i + chunk]]) ** 2, 1)
                           for i in range(0, len(I), chunk)])


orig = pair_sqdist(X, I, J)

k_bound = int(np.ceil(4 * np.log(n) / (eps**2 / 2 - eps**3 / 3)))
print(f"Can JL cho eps={eps}: k >= {k_bound}")
ks = [10, 50, 100, 250, 500, 1000, k_bound]
fig, ax = plt.subplots(figsize=(7, 4))
for k in ks:
    R = rng.standard_normal((D, k)).astype(np.float32) / np.sqrt(k)
    Y = X @ R
    ratio = pair_sqdist(Y, I, J) / orig
    frac = np.mean((ratio < 1 - eps) | (ratio > 1 + eps))
    print(f"k={k:5d}  ty so: TB={ratio.mean():.4f} SD={ratio.std():.4f} "
          f"[min,max]=[{ratio.min():.3f},{ratio.max():.3f}]  ty le cap vuot eps: {frac:.4f}"
          f"   (ly thuyet SD ~ sqrt(2/k) = {np.sqrt(2/k):.4f})")
    ax.hist(ratio, bins=100, histtype="step", density=True, label=f"k={k}")
ax.axvline(1 - eps, ls="--", c="k"); ax.axvline(1 + eps, ls="--", c="k")
ax.set_xlabel("ty so meo"); ax.set_ylabel("mat do"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("reports/c3_jl.png", dpi=150)
print("da luu reports/c3_jl.png")

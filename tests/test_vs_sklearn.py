"""Doi chieu cai dat Phan A voi thu vien chuan. Chay: python -m pytest -q tests/"""
import numpy as np
from scipy import stats
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA, IncrementalPCA as SkIPCA, KernelPCA as SkKPCA
from sklearn.utils.extmath import randomized_svd as sk_rsvd

from lowrank import (PCAEig, PCASVD, IncrementalPCA, KernelPCA, LinearAutoencoder,
                     PCAMonitor, randomized_svd, power_iteration, top_k_power, tan_angle)

RNG = np.random.default_rng(0)


def data(n=500, d=20, rank=5, noise=0.1, rng=RNG):
    A = rng.standard_normal((n, rank)) @ rng.standard_normal((rank, d)) * 3
    return A + noise * rng.standard_normal((n, d)) + rng.standard_normal(d) * 5


def same_up_to_sign(A, B, tol):
    s = np.sign(np.sum(A * B, axis=1))[:, None]
    return np.max(np.abs(A - s * B)) < tol


def test_pca_eig_svd_vs_sklearn():
    X = data()
    sk = PCA(5).fit(X)
    for M in (PCAEig(5), PCASVD(5)):
        m = M.fit(X)
        assert np.allclose(m.explained_variance_, sk.explained_variance_, rtol=1e-8)
        assert same_up_to_sign(m.components_, sk.components_, 1e-6)


def test_pca_numerical_stability():
    """Du lieu co pho rat lech: PCAEig mat do chinh xac o gia tri rieng nho, PCASVD thi khong."""
    rng = np.random.default_rng(1)
    U, _ = np.linalg.qr(rng.standard_normal((200, 6)))
    V, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    s = np.array([1e0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10])
    X = U @ np.diag(s) @ V.T
    X -= X.mean(0)
    true = (np.linalg.svd(X, compute_uv=False) ** 2) / 199
    e_eig = PCAEig().fit(X).explained_variance_
    e_svd = PCASVD().fit(X).explained_variance_
    rel = lambda e: np.abs(e[-1] - true[-1]) / true[-1]
    assert rel(e_svd) < 1e-3 and rel(e_eig) > 1e-1


def test_randomized_svd():
    X = data(2000, 300, rank=10)
    U, s, Vt = randomized_svd(X, 10, rng=0)
    s_true = np.linalg.svd(X, compute_uv=False)[:10]
    assert np.allclose(s, s_true, rtol=1e-6)
    _, s_sk, _ = sk_rsvd(X, 10, random_state=0)
    assert np.allclose(s, s_sk, rtol=1e-6)


def test_power_iteration_rate():
    """B5: tan goc giam it nhat theo |lambda2/lambda1|^t."""
    rng = np.random.default_rng(2)
    Q, _ = np.linalg.qr(rng.standard_normal((50, 50)))
    lam = np.r_[10.0, 8.0, rng.uniform(0, 5, 48)]
    A = Q @ np.diag(lam) @ Q.T
    _, _, hist = power_iteration(A, n_iter=40, tol=0, rng=3)
    t0 = tan_angle(hist[0], Q[:, 0])
    for t in range(1, 40):
        assert tan_angle(hist[t], Q[:, 0]) <= (0.8 ** t) * t0 * (1 + 1e-8)


def test_top_k_power():
    X = data(1000, 50, rank=5, noise=0.5)
    s, Vt = top_k_power(X, 3, n_iter=2000, tol=1e-13)
    _, s_true, Vt_true = np.linalg.svd(X, full_matrices=False)
    assert np.allclose(s, s_true[:3], rtol=1e-6)


def test_incremental_pca_vs_sklearn_and_batch():
    X = data(1000, 20)
    ours = IncrementalPCA(5).fit(X, batch_size=100)
    sk = SkIPCA(5, batch_size=100).fit(X)
    assert np.allclose(ours.mean_, sk.mean_)
    assert np.allclose(ours.explained_variance_, sk.explained_variance_, rtol=1e-6)
    assert same_up_to_sign(ours.components_, sk.components_, 1e-6)
    full = IncrementalPCA(20).fit(X, batch_size=100)  # k = d -> trung PCA theo lo
    assert np.allclose(full.explained_variance_[:5], PCA(5).fit(X).explained_variance_, rtol=1e-8)


def test_kernel_pca_vs_sklearn():
    X = data(300, 8)
    X = (X - X.mean(0)) / X.std(0)
    ours = KernelPCA(4, gamma=0.05).fit(X)
    sk = SkKPCA(4, kernel="rbf", gamma=0.05, eigen_solver="dense").fit(X)
    assert np.allclose(ours.eigenvalues_, sk.eigenvalues_, rtol=1e-6)
    Xt = data(50, 8)
    Xt = (Xt - X.mean(0)) / 1.0
    A, B = ours.transform(Xt), sk.transform(Xt)
    assert same_up_to_sign(A.T, B.T, 1e-6)


def test_linear_ae_recovers_pca_subspace():
    X = data(500, 10, rank=3, noise=0.05)
    ae = LinearAutoencoder(3, n_iter=20000, tol=1e-15).fit(X)
    P = PCA(3).fit(X).components_.T
    ang = subspace_angles(ae.subspace_basis(), P)
    assert np.max(ang) < 1e-3


def test_monitor_limits_false_alarm_rate():
    """Du lieu Gauss: ty le bao dong gia o gioi han ly thuyet ~ alpha (kiem chung B6 + JM)."""
    rng = np.random.default_rng(4)
    d, k = 10, 3
    L = np.diag(np.r_[5.0, 3.0, 2.0, np.full(d - 3, 0.3)])
    Xtr = rng.standard_normal((5000, d)) @ L
    Xte = rng.standard_normal((50000, d)) @ L
    m = PCAMonitor(k, alpha=0.01, standardize=False).fit(Xtr)
    far_t2 = np.mean(m.t2(Xte) > m.t2_limit("F"))
    far_spe = np.mean(m.spe(Xte) > m.spe_limit("jm"))
    assert abs(far_t2 - 0.01) < 0.003 and abs(far_spe - 0.01) < 0.003
    # B6: T^2 voi tham so da biet ~ chi2_k
    T = Xte[:, :k] / np.diag(L)[:k]
    assert stats.kstest(np.sum(T**2, 1), "chi2", args=(k,)).pvalue > 0.01

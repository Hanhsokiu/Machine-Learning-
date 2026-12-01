"""A3 (phan 1) - PCA ham nhan (Schoelkopf, Smola & Mueller, Neural Computation 1998).

1. K_ij = k(x_i, x_j)
2. Quy tam trong khong gian dac trung: Kc = K - 1_n K - K 1_n + 1_n K 1_n  (1_n = ma tran 1/n)
3. Kc a = lambda a ; chuan hoa a_j <- a_j / sqrt(lambda_j) de vector trong khong gian
   dac trung co chuan 1.
4. Diem moi x: k_x = [k(x, x_i)]_i, quy tam bang thong ke tap huan luyen, toa do = kc_x^T a.
Diem bat thuong cho Phan D: sai so tai tao trong khong gian dac trung
   ||phi_c(x)||^2 - ||P phi_c(x)||^2 tinh duoc chi qua ham nhan (Hoffmann 2007).
"""
from __future__ import annotations

import numpy as np


def rbf_kernel(X, Y, gamma):
    X2 = np.einsum("ij,ij->i", X, X)[:, None]
    Y2 = np.einsum("ij,ij->i", Y, Y)[None, :]
    D = np.maximum(X2 + Y2 - 2 * X @ Y.T, 0.0)
    return np.exp(-gamma * D)


def median_heuristic_gamma(X, max_n=2000, rng=0):
    """gamma = 1 / median(||x_i - x_j||^2): diem khoi dau hop ly cho luoi tim gamma."""
    rng = np.random.default_rng(rng)
    idx = rng.choice(len(X), size=min(len(X), max_n), replace=False)
    Z = X[idx]
    Z2 = np.einsum("ij,ij->i", Z, Z)
    D = Z2[:, None] + Z2[None, :] - 2 * Z @ Z.T
    med = np.median(D[np.triu_indices_from(D, 1)])
    return 1.0 / max(med, 1e-12)


class KernelPCA:
    def __init__(self, n_components: int, gamma: float | None = None):
        self.n_components = n_components
        self.gamma = gamma

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.X_fit_ = X
        if self.gamma is None:
            self.gamma = median_heuristic_gamma(X)
        K = rbf_kernel(X, X, self.gamma)
        n = K.shape[0]
        self.K_col_mean_ = K.mean(axis=0)
        self.K_all_mean_ = K.mean()
        Kc = K - self.K_col_mean_[None, :] - self.K_col_mean_[:, None] + self.K_all_mean_
        w, A = np.linalg.eigh(Kc)
        order = np.argsort(w)[::-1][: self.n_components]
        w, A = np.clip(w[order], 1e-12, None), A[:, order]
        self.eigenvalues_ = w
        self.alphas_ = A / np.sqrt(w)  # he so da chuan hoa
        self._unit_A = A
        return self

    def _center(self, Kx):
        row_mean = Kx.mean(axis=1, keepdims=True)
        return Kx - self.K_col_mean_[None, :] - row_mean + self.K_all_mean_

    def transform(self, X):
        Kx = rbf_kernel(np.asarray(X, float), self.X_fit_, self.gamma)
        return self._center(Kx) @ self.alphas_

    def reconstruction_error(self, X):
        """||phi_c(x)||^2 - sum_j t_j^2 ; voi RBF k(x,x)=1."""
        X = np.asarray(X, float)
        Kx = rbf_kernel(X, self.X_fit_, self.gamma)
        norm2 = 1.0 - 2 * Kx.mean(axis=1) + self.K_all_mean_
        T = self._center(Kx) @ self.alphas_
        return norm2 - np.einsum("ij,ij->i", T, T)

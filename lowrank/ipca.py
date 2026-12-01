"""A2 (phan 2) - PCA tang dan cho du lieu dong (Ross, Lim, Lin & Yang, IJCV 2008).

Cap nhat theo khoi, hieu chinh dung trung binh mau (diem khac voi cac phuong phap cu).
Giu (mu_n, n, S, V) voi S, V la k gia tri ky di / vector ky di phai cua du lieu cu da quy tam.
Khi co khoi moi B (m x d), trung binh khoi mu_B:
    M = [ diag(S) V^T ;
          B - mu_B ;
          sqrt(n m / (n + m)) (mu_n - mu_B) ]
    SVD(M) -> giu k thanh phan dau; mu_{n+m} = (n mu_n + m mu_B)/(n+m).
Hang cuoi bu phan phuong sai do dich trung binh, nen ket qua TRUNG KHOP PCA theo lo khi
k du lon (k >= hang du lieu). Day cung la thuat toan cua sklearn.decomposition.IncrementalPCA.
forget < 1 lam mo dan du lieu cu (Ross et al., muc 3.2) - huu ich khi thiet bi troi dan.
"""
from __future__ import annotations

import numpy as np

from .pca import _sign_flip


class IncrementalPCA:
    def __init__(self, n_components: int, forget: float = 1.0):
        self.n_components = n_components
        self.forget = forget
        self.n_samples_seen_ = 0

    def partial_fit(self, B: np.ndarray) -> "IncrementalPCA":
        B = np.asarray(B, dtype=np.float64)
        m, d = B.shape
        mu_B = B.mean(axis=0)
        if self.n_samples_seen_ == 0:
            M = B - mu_B
            mean_new = mu_B
            n_eff = m
        else:
            n = self.n_samples_seen_ * self.forget
            mean_new = (n * self.mean_ + m * mu_B) / (n + m)
            corr = np.sqrt(n * m / (n + m)) * (self.mean_ - mu_B)
            M = np.vstack([
                np.sqrt(self.forget) * self.singular_values_[:, None] * self.components_,
                B - mu_B,
                corr[None, :],
            ])
            n_eff = n + m
        _, s, Vt = np.linalg.svd(M, full_matrices=False)
        k = min(self.n_components, len(s))
        self.components_ = _sign_flip(Vt[:k])
        # giu dau cua Vt khop voi components_ sau khi lat dau
        self.singular_values_ = s[:k]
        self.mean_ = mean_new
        self.n_samples_seen_ = n_eff
        self.explained_variance_ = s[:k] ** 2 / (n_eff - 1)
        return self

    def fit(self, X: np.ndarray, batch_size: int = 100) -> "IncrementalPCA":
        X = np.asarray(X, dtype=np.float64)
        self.n_samples_seen_ = 0
        for start in range(0, X.shape[0], batch_size):
            batch = X[start:start + batch_size]
            if batch.shape[0] < 2 and self.n_samples_seen_ == 0:
                continue
            self.partial_fit(batch)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, float) - self.mean_) @ self.components_.T

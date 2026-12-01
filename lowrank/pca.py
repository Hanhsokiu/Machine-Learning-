"""A1 - PCA cai dat tu dau bang NumPy theo hai cach.

* PCAEig : phan ra gia tri rieng cua ma tran hiep phuong sai S = Xc^T Xc / (n-1)
* PCASVD : SVD cua ma tran du lieu quy tam Xc = U diag(s) V^T, lambda_i = s_i^2/(n-1)

Ca hai co cung giao dien fit / transform / inverse_transform / reconstruction_error
de dung chung voi PCAMonitor (A4) va Phan D.
"""
from __future__ import annotations

import numpy as np


def _sign_flip(components: np.ndarray) -> np.ndarray:
    """Quy uoc dau tat dinh: phan tu co |gia tri| lon nhat cua moi thanh phan la duong.

    Vector rieng chi xac dinh den dau +/-; can quy uoc de so sanh hai cai dat.
    """
    idx = np.argmax(np.abs(components), axis=1)
    signs = np.sign(components[np.arange(components.shape[0]), idx])
    signs[signs == 0] = 1.0
    return components * signs[:, None]


class _BasePCA:
    def __init__(self, n_components: int | float | None = None, standardize: bool = False):
        """n_components: so nguyen k, hoac so thuc trong (0,1) = ty le phuong sai can giu."""
        self.n_components = n_components
        self.standardize = standardize

    # ----- chuan hoa -----
    def _prep_fit(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        self.n_samples_, self.n_features_ = X.shape
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        if self.standardize:  # PCA tren ma tran tuong quan (bai C2)
            self.scale_ = Xc.std(axis=0, ddof=1)
            self.scale_[self.scale_ == 0] = 1.0
            Xc = Xc / self.scale_
        else:
            self.scale_ = np.ones(self.n_features_)
        return Xc

    def _prep(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def _choose_k(self, eigvals: np.ndarray) -> int:
        k = self.n_components
        if k is None:
            return len(eigvals)
        if isinstance(k, float) and 0 < k < 1:
            ratio = np.cumsum(eigvals) / eigvals.sum()
            return int(np.searchsorted(ratio, k) + 1)
        return int(k)

    def _finish(self, eigvals_all: np.ndarray, V_all: np.ndarray) -> None:
        """eigvals_all giam dan, V_all co cot la vector rieng tuong ung."""
        eigvals_all = np.clip(eigvals_all, 0.0, None)  # loai am do sai so lam tron
        self.all_eigenvalues_ = eigvals_all  # can cho gioi han SPE (Jackson-Mudholkar)
        k = self._choose_k(eigvals_all)
        self.n_components_ = k
        self.components_ = _sign_flip(V_all[:, :k].T)  # (k, d)
        self.explained_variance_ = eigvals_all[:k]
        self.explained_variance_ratio_ = eigvals_all[:k] / eigvals_all.sum()

    # ----- giao dien chung -----
    def transform(self, X: np.ndarray) -> np.ndarray:
        return self._prep(X) @ self.components_.T

    def inverse_transform(self, T: np.ndarray) -> np.ndarray:
        return (T @ self.components_) * self.scale_ + self.mean_

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """SPE tren khong gian da chuan hoa: ||x - P P^T x||^2 cho tung mau."""
        Z = self._prep(X)
        R = Z - (Z @ self.components_.T) @ self.components_
        return np.einsum("ij,ij->i", R, R)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class PCAEig(_BasePCA):
    """PCA qua np.linalg.eigh cua ma tran hiep phuong sai (d x d).

    Nhuoc diem so hoc: tao S = Xc^T Xc binh phuong so dieu kien, kappa(S) = kappa(Xc)^2,
    nen cac gia tri rieng nho (~ eps * lambda_1) bi mat do lam tron.
    """

    def fit(self, X: np.ndarray) -> "PCAEig":
        Xc = self._prep_fit(X)
        S = Xc.T @ Xc / (self.n_samples_ - 1)
        w, V = np.linalg.eigh(S)  # tang dan
        order = np.argsort(w)[::-1]
        self._finish(w[order], V[:, order])
        return self


class PCASVD(_BasePCA):
    """PCA qua SVD rut gon cua Xc (n x d). On dinh hon PCAEig."""

    def fit(self, X: np.ndarray) -> "PCASVD":
        Xc = self._prep_fit(X)
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        eig = s**2 / (self.n_samples_ - 1)
        self.singular_values_all_ = s
        self._finish(eig, Vt.T)
        return self

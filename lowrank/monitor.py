"""A4 - Thong ke giam sat T^2 Hotelling va SPE (Q) cung gioi han kiem soat.

Cho mo hinh PCA k thanh phan, t = P^T (x - mu), residual e = (I - P P^T)(x - mu):
    T^2 = sum_{i<=k} t_i^2 / lambda_i          SPE = ||e||^2 = sum_{i>k} t_i^2
Gioi han T^2 (muc y nghia alpha):
  * 'chi2'  : chi2_k(1-alpha)  -  dung khi mu, Sigma da biet (menh de B6)
  * 'F'     : k (n-1)(n+1) / (n (n-k)) F_{k, n-k}(1-alpha)
              - Phase II: quan sat MOI doc lap voi n mau dung de uoc luong (Tracy, Young & Mason 1992)
Gioi han SPE, voi theta_j = sum_{i>k} lambda_i^j, h0 = 1 - 2 theta1 theta3 / (3 theta2^2):
  * 'jm'    : Jackson & Mudholkar (1979)
              Q_a = theta1 [ z_a sqrt(2 theta2 h0^2)/theta1 + 1 + theta2 h0 (h0-1)/theta1^2 ]^(1/h0)
  * 'box'   : xap xi Box (1954): SPE ~ g chi2_h, g = theta2/theta1, h = theta1^2/theta2
Gioi han thuc nghiem: phan vi (1-alpha) cua thong ke tren DU LIEU KIEM DINH binh thuong
(khong phai tap huan luyen - tren tap huan luyen thong ke bi chech thap).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .pca import PCASVD


class PCAMonitor:
    def __init__(self, n_components=0.9, alpha=0.01, standardize=True):
        self.n_components = n_components
        self.alpha = alpha
        self.standardize = standardize

    def fit(self, X_normal):
        self.pca_ = PCASVD(self.n_components, standardize=self.standardize).fit(X_normal)
        self.k_ = self.pca_.n_components_
        self.n_ = self.pca_.n_samples_
        lam = self.pca_.all_eigenvalues_
        self.lam_k_ = lam[: self.k_]
        self.lam_res_ = lam[self.k_:]
        return self

    # ---------- thong ke ----------
    def t2(self, X):
        T = self.pca_.transform(X)
        return np.sum(T**2 / self.lam_k_, axis=1)

    def spe(self, X):
        return self.pca_.reconstruction_error(X)

    # ---------- gioi han ly thuyet ----------
    def t2_limit(self, method="F", alpha=None):
        a = self.alpha if alpha is None else alpha
        k, n = self.k_, self.n_
        if method == "chi2":
            return stats.chi2.ppf(1 - a, k)
        if method == "F":
            return k * (n - 1) * (n + 1) / (n * (n - k)) * stats.f.ppf(1 - a, k, n - k)
        raise ValueError(method)

    def spe_limit(self, method="jm", alpha=None):
        a = self.alpha if alpha is None else alpha
        th1, th2, th3 = (np.sum(self.lam_res_**j) for j in (1, 2, 3))
        if th1 <= 0:
            return 0.0
        if method == "box":
            g, h = th2 / th1, th1**2 / th2
            return g * stats.chi2.ppf(1 - a, h)
        if method == "jm":
            h0 = 1 - 2 * th1 * th3 / (3 * th2**2)
            z = stats.norm.ppf(1 - a)
            return th1 * (z * np.sqrt(2 * th2 * h0**2) / th1 + 1 + th2 * h0 * (h0 - 1) / th1**2) ** (1 / h0)
        raise ValueError(method)

    # ---------- gioi han thuc nghiem ----------
    def calibrate(self, X_val_normal, alpha=None):
        a = self.alpha if alpha is None else alpha
        self.t2_emp_ = np.quantile(self.t2(X_val_normal), 1 - a)
        self.spe_emp_ = np.quantile(self.spe(X_val_normal), 1 - a)
        return self

    def predict(self, X, limits="empirical", combine="or"):
        """1 = bat thuong. combine='or': bao dong neu T^2 HOAC SPE vuot nguong."""
        if limits == "empirical":
            lt, ls = self.t2_emp_, self.spe_emp_
        else:
            lt, ls = self.t2_limit(), self.spe_limit()
        a, b = self.t2(X) > lt, self.spe(X) > ls
        return (a | b if combine == "or" else a & b).astype(int)

    def contributions(self, x):
        """Dong gop cua tung bien vao SPE: e_j^2 (tong = SPE) - chi ra dac trung/dai tan gay bao dong."""
        z = self.pca_._prep(np.atleast_2d(x))
        P = self.pca_.components_
        e = z - (z @ P.T) @ P
        return e**2

    def contributions_t2(self, x):
        """Dong gop cua tung bien vao T^2 theo phan ra day du (Alcala & Qin, J. Process Control 2011):
        c = (P^T L^{-1/2} P z)^2 tung phan tu; vi P P^T = I_k nen tong c = z^T P^T L^{-1} P z = T^2."""
        z = self.pca_._prep(np.atleast_2d(x))
        P = self.pca_.components_                          # (k, d)
        M_half = P.T @ (P / np.sqrt(self.lam_k_)[:, None])  # P^T L^{-1/2} P, doi xung
        return (z @ M_half) ** 2

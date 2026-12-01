"""A2 (phan 1) - SVD ngau nhien (Halko, Martinsson & Tropp, SIAM Review 2011) va lap luy thua.

Thuat toan (Alg. 4.4 + 5.1 trong HMT 2011):
  Giai doan A - tim co so Q xap xi mien gia tri cua A:
    1. Omega ~ N(0,1), kich thuoc n x (k + p)       (p = oversampling, thuong 5-10)
    2. Y = A Omega ; Q = qr(Y)
    3. Lap q lan (subspace iteration, tai truc giao hoa moi buoc de tranh mat do chinh xac):
         Q = qr(A^T Q) ; Q = qr(A Q)
  Giai doan B - phan ra tren khong gian nho:
    4. B = Q^T A  ((k+p) x n) ; B = U_b S V^T ; U = Q U_b
Sai so ky vong (HMT Thm 10.6, q = 0):
  E||A - Q Q^T A|| <= [1 + 4 sqrt(k+p)/(p-1) * sqrt(min(m,n))] sigma_{k+1}
voi q lan lap, he so truoc sigma_{k+1} bi nang len luy thua 1/(2q+1).
"""
from __future__ import annotations

import numpy as np


def randomized_range_finder(A, size, n_iter=2, rng=None):
    rng = np.random.default_rng(rng)
    Omega = rng.standard_normal((A.shape[1], size))
    Q, _ = np.linalg.qr(A @ Omega)
    for _ in range(n_iter):
        Q, _ = np.linalg.qr(A.T @ Q)
        Q, _ = np.linalg.qr(A @ Q)
    return Q


def randomized_svd(A, k, oversample=10, n_iter=2, rng=None):
    """Tra ve U (m x k), s (k,), Vt (k x n) xap xi SVD cat cut bac k cua A."""
    A = np.asarray(A, dtype=np.float64)
    Q = randomized_range_finder(A, k + oversample, n_iter=n_iter, rng=rng)
    B = Q.T @ A
    Ub, s, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    return U[:, :k], s[:k], Vt[:k]


def power_iteration(A, n_iter=1000, tol=1e-10, rng=None, v0=None):
    """Lap luy thua cho ma tran doi xung A: v_{t+1} = A v_t / ||A v_t|| (B5).

    Tra ve (lambda_1, u_1, lich su goc tan(angle) neu biet u_true thi tinh ben ngoai).
    Voi ma tran du lieu X, goi power_iteration(X.T @ X) hoac dung ham top_singular ben duoi.
    """
    rng = np.random.default_rng(rng)
    v = rng.standard_normal(A.shape[0]) if v0 is None else np.asarray(v0, float)
    v /= np.linalg.norm(v)
    history = [v.copy()]
    lam = 0.0
    for _ in range(n_iter):
        w = A @ v
        lam_new = v @ w  # thuong Rayleigh
        v_new = w / np.linalg.norm(w)
        history.append(v_new.copy())
        if abs(lam_new - lam) <= tol * max(1.0, abs(lam_new)):
            v, lam = v_new, lam_new
            break
        v, lam = v_new, lam_new
    return lam, v, np.array(history)


def top_k_power(X, k, n_iter=200, tol=1e-10, rng=None):
    """k vector ky di phai dau tien cua X bang lap luy thua + giam bac (deflation).

    Khong tao X^T X tuong minh: moi buoc tinh X^T (X v). Dung cho bai C4.
    """
    rng = np.random.default_rng(rng)
    X = np.asarray(X, dtype=np.float64)
    d = X.shape[1]
    V = np.zeros((d, k))
    s = np.zeros(k)
    for j in range(k):
        v = rng.standard_normal(d)
        v /= np.linalg.norm(v)
        for _ in range(n_iter):
            w = X.T @ (X @ v)
            w -= V[:, :j] @ (V[:, :j].T @ w)  # chieu ra khoi cac vector da tim
            nw = np.linalg.norm(w)
            v_new = w / nw
            if np.linalg.norm(v_new - v) < tol:
                v = v_new
                break
            v = v_new
        V[:, j] = v
        s[j] = np.linalg.norm(X @ v)
    return s, V.T


def tan_angle(v, u):
    """tan cua goc giua hai vector (dung kiem chung B5)."""
    c = abs(v @ u) / (np.linalg.norm(v) * np.linalg.norm(u))
    c = min(c, 1.0)
    return np.sqrt(max(1 - c**2, 0.0)) / max(c, 1e-300)

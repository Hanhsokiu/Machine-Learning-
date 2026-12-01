"""A3 (phan 2) - Bo tu ma hoa tuyen tinh huan luyen bang ha gradient (khong dung autograd).

Mo hinh: z = W_e^T x  (k chieu), x_hat = W_d z, voi x da quy tam.
Mat mat: L = 1/(2n) ||Xc - Xc W_e W_d^T||_F^2   (W_e, W_d deu d x k)
Gradient (dat R = Xc W_e W_d^T - Xc):
    dL/dW_d = (1/n) R^T Xc W_e
    dL/dW_e = (1/n) Xc^T R W_d
Baldi & Hornik (1989) - menh de B3: moi cuc tieu dia phuong la toan cuc va W_d W_e^T la phep
chieu truc giao len khong gian con chinh, NHUNG W_d khong nhat thiet truc giao, cac cot cua
W_d chi sinh ra cung khong gian con (sai khac mot phep bien doi kha nghich). Vi vay so sanh
voi PCA bang GOC CHINH (principal angles), khong so tung vector.
Them weight decay nho (lambda > 0) thi nghiem bi ep ve dang doi xung W_e = W_d
va cac cot hoi tu ve dung vector rieng (Kunin et al., ICML 2019).
"""
from __future__ import annotations

import numpy as np


class LinearAutoencoder:
    def __init__(self, n_components, lr=None, n_iter=5000, weight_decay=0.0, tol=1e-12, rng=0):
        self.k = n_components
        self.lr = lr
        self.n_iter = n_iter
        self.wd = weight_decay
        self.tol = tol
        self.rng = rng

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        n, d = Xc.shape
        rng = np.random.default_rng(self.rng)
        We = rng.standard_normal((d, self.k)) * 0.01
        Wd = rng.standard_normal((d, self.k)) * 0.01
        # buoc hoc theo hang so Lipschitz xap xi: lambda_max(Xc^T Xc / n)
        lam1 = np.linalg.norm(Xc, 2) ** 2 / n
        lr = self.lr if self.lr is not None else 0.5 / lam1
        self.loss_history_ = []
        prev = np.inf
        for it in range(self.n_iter):
            Z = Xc @ We
            R = Z @ Wd.T - Xc
            loss = 0.5 * np.sum(R * R) / n + 0.5 * self.wd * (np.sum(We**2) + np.sum(Wd**2))
            self.loss_history_.append(loss)
            gWd = R.T @ Z / n + self.wd * Wd
            gWe = Xc.T @ (R @ Wd) / n + self.wd * We
            Wd -= lr * gWd
            We -= lr * gWe
            if abs(prev - loss) < self.tol * max(1.0, loss):
                break
            prev = loss
        self.W_enc_, self.W_dec_ = We, Wd
        self.n_iter_ = it + 1
        return self

    def subspace_basis(self):
        """Co so truc chuan cua khong gian con sinh boi W_dec (de so voi PCA)."""
        Q, _ = np.linalg.qr(self.W_dec_)
        return Q

    def reconstruction_error(self, X):
        Xc = np.asarray(X, float) - self.mean_
        R = Xc @ self.W_enc_ @ self.W_dec_.T - Xc
        return np.einsum("ij,ij->i", R, R)

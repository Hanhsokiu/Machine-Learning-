"""C1: kiem chung so lieu tinh tay; C2: PCA tren hiep phuong sai vs tuong quan."""
import numpy as np

from lowrank import PCASVD

# ---------------- C1 ----------------
X = np.array([[3, 1], [1, 3], [-3, -1], [-1, -3]], float)
S = np.cov(X.T)  # chia n-1 = 3
w, V = np.linalg.eigh(S)
print("C1  S =\n", S)
print("    gia tri rieng:", w[::-1], " ty le giai thich:", w[::-1] / w.sum())
print("    PC1:", V[:, -1])
U, s, Vt = np.linalg.svd(X - X.mean(0))
X1 = s[0] * np.outer(U[:, 0], Vt[0])
print("    sai so tai tao ||X - X_1||_F^2 =", np.sum((X - X1) ** 2), " = sigma_2^2 =", s[1] ** 2)

# ---------------- C2 ----------------
rng = np.random.default_rng(0)
n = 1000
rpm = rng.normal(1200, 150, n)                  # don vi vong/phut  (phuong sai ~ 2e4)
rms = 0.002 * rpm + rng.normal(0, 0.3, n)       # m/s^2              (phuong sai ~ 0.2)
temp = 30 + 0.01 * rpm + rng.normal(0, 1, n)    # do C
Z = np.column_stack([rpm, rms, temp])
for std in (False, True):
    p = PCASVD(3, standardize=std).fit(Z)
    label = "tuong quan " if std else "hiep phuong sai"
    print(f"C2  PCA {label}: ty le = {np.round(p.explained_variance_ratio_, 4)}")
    print("    PC1 =", np.round(p.components_[0], 4))
print("    -> Khong chuan hoa, PC1 gan nhu chi la truc 'rpm' vi don vi do lon nhat;")
print("       sau chuan hoa, PC1 phan anh cau truc tuong quan chung cua ca ba bien.")

# Doi don vi toc do (vong/phut -> vong/giay): PCA hiep phuong sai doi han, PCA tuong quan khong doi
Z2 = np.column_stack([rpm / 60, rms, temp])
for std in (False, True):
    p = PCASVD(3, standardize=std).fit(Z2)
    label = "tuong quan " if std else "hiep phuong sai"
    print(f"C2  (vong/giay) PCA {label}: ty le = {np.round(p.explained_variance_ratio_, 4)}, PC1 = {np.round(p.components_[0], 3)}")
# Gia tri ly thuyet theo mo hinh sinh du lieu
C = np.array([[150**2, 0.002 * 150**2, 0.01 * 150**2],
              [0.002 * 150**2, (0.002 * 150)**2 + 0.3**2, 0.002 * 0.01 * 150**2],
              [0.01 * 150**2, 0.002 * 0.01 * 150**2, (0.01 * 150)**2 + 1.0]])
sd = np.sqrt(np.diag(C)); R = C / np.outer(sd, sd)
w, V = np.linalg.eigh(R)
print("C2  ly thuyet: do lech chuan =", np.round(sd, 3), " tuong quan =", np.round(R[np.triu_indices(3, 1)], 3))
print("    ty le (tuong quan) =", np.round(w[::-1] / 3, 4), " PC1 =", np.round(V[:, -1] * np.sign(V[0, -1]), 3))

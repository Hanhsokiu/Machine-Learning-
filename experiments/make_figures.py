"""Sinh toan bo hinh va bang so lieu (JSON) cho bao cao: Phan A, B (kiem chung), C va CWRU.

Chay: python experiments/make_figures.py   (can chay cwru_validation.py truoc cho cac hinh CWRU)
Ket qua: reports/figures/*.pdf va reports/results/*.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lowrank import (PCAEig, PCASVD, IncrementalPCA, LinearAutoencoder, PCAMonitor,  # noqa: E402
                     power_iteration, tan_angle)

FIG = ROOT / "reports" / "figures"
RES = ROOT / "reports" / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150, "savefig.bbox": "tight"})
C1, C2, C3, C4 = "#1f4e79", "#c0504d", "#4f8f3a", "#7f6000"
out = {}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=130)  # ban PNG cho giao dien web
    plt.close(fig)


# ---------------------------------------------------------------- A1: do on dinh so hoc
rng = np.random.default_rng(0)
kappas = np.logspace(1, 12, 23)
err_eig, err_svd = [], []
for kap in kappas:
    e1, e2 = [], []
    for rep in range(5):
        U, _ = np.linalg.qr(rng.standard_normal((300, 8)))
        V, _ = np.linalg.qr(rng.standard_normal((8, 8)))
        s = np.logspace(0, -np.log10(kap), 8)
        X = U @ np.diag(s) @ V.T
        X -= X.mean(0)
        true = np.linalg.svd(X, compute_uv=False)[-1] ** 2 / 299
        e1.append(abs(PCAEig().fit(X).explained_variance_[-1] - true) / true)
        e2.append(abs(PCASVD().fit(X).explained_variance_[-1] - true) / true)
    err_eig.append(np.median(e1)); err_svd.append(np.median(e2))
fig, ax = plt.subplots(figsize=(5, 3))
ax.loglog(kappas, np.maximum(err_eig, 1e-17), "o-", c=C2, ms=3, label="PCAEig (eigh của $S$)")
ax.loglog(kappas, np.maximum(err_svd, 1e-17), "s-", c=C1, ms=3, label="PCASVD (SVD của $X_c$)")
ax.loglog(kappas, 2.2e-16 * kappas**2, "--", c="gray", lw=0.8, label=r"$\varepsilon_{máy}\,\kappa^2$")
ax.set_ylim(1e-17, 1e3); ax.set_xlabel(r"số điều kiện $\kappa(X_c)$")
ax.set_ylabel(r"sai số tương đối của $\lambda_{\min}$"); ax.legend(fontsize=7)
save(fig, "a1_stability")
out["a1"] = {"kappa": kappas.tolist(), "err_eig": err_eig, "err_svd": err_svd}

# ---------------------------------------------------------------- A2: IPCA = PCA theo lo
X = rng.standard_normal((2000, 30)) @ rng.standard_normal((30, 30)) + 3
diffs = {}
for bs in (50, 200, 1000):
    ip = IncrementalPCA(30).fit(X, batch_size=bs)
    diffs[bs] = float(np.max(np.abs(ip.explained_variance_[:10] - PCA(10).fit(X).explained_variance_)
                             / PCA(10).fit(X).explained_variance_))
out["a2_ipca_rel_diff"] = diffs

# ---------------------------------------------------------------- A3: AE tuyen tinh
Xa = rng.standard_normal((500, 3)) @ rng.standard_normal((3, 10)) * 2 + 0.1 * rng.standard_normal((500, 10))
P = PCA(3).fit(Xa).components_.T
angles, losses, its = [], [], []
ae = LinearAutoencoder(3, n_iter=1, tol=0, rng=1)
# huan luyen tung doan de ghi lai goc chinh
import copy  # noqa: E402
Xc = Xa - Xa.mean(0)
n = len(Xc)
r2 = np.random.default_rng(1)
We = r2.standard_normal((10, 3)) * 0.01; Wd = r2.standard_normal((10, 3)) * 0.01
lr = 0.5 / (np.linalg.norm(Xc, 2) ** 2 / n)
for it in range(20001):
    Z = Xc @ We; R = Z @ Wd.T - Xc
    if it % 50 == 0:
        losses.append(0.5 * np.sum(R * R) / n)
        Q, _ = np.linalg.qr(Wd); angles.append(np.max(subspace_angles(Q, P))); its.append(it)
    gWd = R.T @ Z / n; gWe = Xc.T @ (R @ Wd) / n
    Wd -= lr * gWd; We -= lr * gWe
opt = 0.5 * np.sum(np.linalg.svd(Xc, compute_uv=False)[3:] ** 2) / n
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
fig.subplots_adjust(wspace=0.45)  # du cho nhan truc tung cua hinh phai
ax[0].loglog(np.array(its) + 1, np.array(losses) - opt + 1e-16, c=C1)
ax[0].set_xlabel("vòng lặp + 1"); ax[0].set_ylabel(r"$L - L^\star$")
ax[1].loglog(np.array(its) + 1, np.array(angles) + 1e-16, c=C2)
ax[1].set_xlabel("vòng lặp + 1"); ax[1].set_ylabel("góc chính lớn nhất (rad)")
save(fig, "a3_linear_ae")
out["a3"] = {"final_angle": float(angles[-1]), "final_gap": float(losses[-1] - opt)}

# ---------------------------------------------------------------- A4/B6: gioi han kiem soat
d, k = 10, 3
L = np.diag(np.r_[5.0, 3.0, 2.0, np.full(d - 3, 0.3)])
far_tab = {}
for n_tr in (50, 200, 5000):
    rows = {}
    for alpha in (0.01, 0.05):
        acc = {"chi2": [], "F": [], "jm": [], "box": []}
        for rep in range(20):
            r3 = np.random.default_rng(100 + rep)
            Xtr = r3.standard_normal((n_tr, d)) @ L
            Xte = r3.standard_normal((20000, d)) @ L
            m = PCAMonitor(k, alpha=alpha, standardize=False).fit(Xtr)
            t2, spe = m.t2(Xte), m.spe(Xte)
            acc["chi2"].append(np.mean(t2 > m.t2_limit("chi2")))
            acc["F"].append(np.mean(t2 > m.t2_limit("F")))
            acc["jm"].append(np.mean(spe > m.spe_limit("jm")))
            acc["box"].append(np.mean(spe > m.spe_limit("box")))
        rows[str(alpha)] = {kk: [float(np.mean(v)), float(np.std(v))] for kk, v in acc.items()}
    far_tab[str(n_tr)] = rows
out["a4_far"] = far_tab
Xte = np.random.default_rng(7).standard_normal((20000, d)) @ L
T = Xte[:, :k] / np.diag(L)[:k]
t2 = np.sort(np.sum(T**2, 1))
q = stats.chi2.ppf((np.arange(1, len(t2) + 1) - 0.5) / len(t2), k)
fig, ax = plt.subplots(figsize=(3.2, 3))
ax.plot(q, t2, ".", ms=1, c=C1); ax.plot([0, q.max()], [0, q.max()], "--", c="gray", lw=0.8)
ax.set_xlabel(r"phân vị $\chi^2_3$"); ax.set_ylabel(r"phân vị $T^2$ thực nghiệm")
save(fig, "b6_qq")
out["b6_ks_p"] = float(stats.kstest(t2, "chi2", args=(k,)).pvalue)

# ---------------------------------------------------------------- B5: lap luy thua
Q, _ = np.linalg.qr(np.random.default_rng(2).standard_normal((50, 50)))
fig, ax = plt.subplots(figsize=(4.5, 2.8))
for ratio, c in ((0.5, C1), (0.8, C2), (0.95, C3)):
    lam = np.r_[10.0, 10 * ratio, np.random.default_rng(3).uniform(0, 10 * ratio * 0.9, 48)]
    A = Q @ np.diag(lam) @ Q.T
    _, _, hist = power_iteration(A, n_iter=60, tol=0, rng=4)
    ta = np.array([tan_angle(h, Q[:, 0]) for h in hist])
    t = np.arange(len(ta))
    ax.semilogy(t, ta, c=c, label=rf"$\lambda_2/\lambda_1={ratio}$")
    ax.semilogy(t, ta[0] * ratio**t, "--", c=c, lw=0.8)
ax.set_xlabel("bước $t$"); ax.set_ylabel(r"$\tan\angle(v_t,u_1)$"); ax.set_ylim(1e-16, 1e2)
ax.legend(fontsize=7, title="nét đứt: cận B5", title_fontsize=7)
save(fig, "b5_power")

# ---------------------------------------------------------------- C3: JL (rut gon de nhanh)
n_pts, D, eps = 1000, 10_000, 0.2
r4 = np.random.default_rng(0)
Xj = r4.standard_normal((n_pts, D)).astype(np.float32)
I, J = np.triu_indices(n_pts, 1)
sel = r4.choice(len(I), 100_000, replace=False); I, J = I[sel], J[sel]
def pair_sqdist(Z, I, J, chunk=5000):
    return np.concatenate([np.sum((Z[I[i:i + chunk]] - Z[J[i:i + chunk]]) ** 2, 1)
                           for i in range(0, len(I), chunk)])


orig = pair_sqdist(Xj, I, J)
kb = int(np.ceil(4 * np.log(n_pts) / (eps**2 / 2 - eps**3 / 3)))
jl = []
fig, ax = plt.subplots(figsize=(5, 2.8))
for kk in (25, 100, 400, kb):
    R = r4.standard_normal((D, kk)).astype(np.float32) / np.sqrt(kk)
    Y = Xj @ R
    ratio = pair_sqdist(Y, I, J) / orig
    jl.append({"k": kk, "mean": float(ratio.mean()), "sd": float(ratio.std()), "sd_theory": float(np.sqrt(2 / kk)),
               "min": float(ratio.min()), "max": float(ratio.max()),
               "frac_out": float(np.mean(np.abs(ratio - 1) > eps))})
    ax.hist(ratio, bins=120, histtype="step", density=True, label=f"k = {kk}")
ax.axvspan(1 - eps, 1 + eps, color="gray", alpha=0.12, lw=0)
ax.set_xlim(0.2, 1.9); ax.set_xlabel(r"tỷ số méo $\|f(u)-f(v)\|^2/\|u-v\|^2$"); ax.legend(fontsize=7)
save(fig, "c3_jl")
out["c3"] = {"k_bound": kb, "rows": jl, "n_pairs": int(len(I))}

# ---------------------------------------------------------------- C4: tu output benchmark
c4_txt = ROOT / "reports" / "c4_output.txt"
c4 = {}
if c4_txt.exists():
    for block in c4_txt.read_text(encoding="utf-8", errors="replace").split("Pho suy giam")[1:]:
        decay = block.split()[0]
        for m in re.finditer(r"  (.+?)\s+thoi gian\s+([\d.]+) \+/- ([\d.]+) s\s+sai so ([\d.]+) \+/- ([\d.]+)", block):
            c4.setdefault(decay, {})[m[1].strip()] = [float(x) for x in m.groups()[1:]]
out["c4"] = c4
if c4.get("nhanh") and c4.get("cham"):
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6), sharey=False)
    for a_, decay in zip(ax, ("nhanh", "cham")):
        for (name, v), mk in zip(c4[decay].items(), "osD^v"):
            a_.errorbar(v[0], v[2], xerr=v[1], yerr=v[3], fmt=mk, label=name, ms=5, capsize=2)
        a_.set_xscale("log"); a_.set_xlabel("thời gian (s)"); a_.set_title(f"phổ suy giảm {'chậm' if decay=='cham' else 'nhanh'}", fontsize=9)
    ax[0].set_ylabel(r"$\|A-\hat A_k\|_2/\sigma_{k+1}$"); ax[1].legend(fontsize=7)
    save(fig, "c4_svd")
else:
    print("Chua co reports/c4_output.txt (chay C4) -> bo qua hinh C4")

# ---------------------------------------------------------------- Phan D: du lieu dien thoai that
# (chay truoc phan CWRU vi phan do co the dung som khi chua tai du lieu CWRU)
sys.path.insert(0, str(ROOT / "experiments"))
import phone_figures  # noqa: E402
phone_figures.main()

# ---------------------------------------------------------------- CWRU
cw = RES / "cwru.json"
if cw.exists():
    res = json.loads(cw.read_text())
    fss = [48000, 12000, 1000, 200]
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.7))
    for mth, c, lab in (("pca_t2", C1, "PCA $T^2$"), ("pca_spe", C2, "PCA SPE"), ("pca_comb", C3, "PCA $T^2$+SPE")):
        auc = [res[f"fs{f}_blocks"][mth]["auc"] for f in fss]
        dr = [res[f"fs{f}_blocks"][mth]["dr"] for f in fss]
        ax[0].errorbar(fss, [a[0] for a in auc], yerr=[a[1] for a in auc], marker="o", c=c, label=lab, capsize=2)
        ax[1].errorbar(fss, [a[0] for a in dr], yerr=[a[1] for a in dr], marker="o", c=c, label=lab, capsize=2)
    for a_ in ax:
        a_.set_xscale("log"); a_.set_xlabel("tần số lấy mẫu (Hz)"); a_.invert_xaxis()
        a_.axvline(200, ls=":", c="gray")
        a_.text(200, 0.02, " 200 Hz\n (điện thoại)", fontsize=7, color="gray", transform=a_.get_xaxis_transform(), ha="right")
    ax[0].set_ylabel("AUC"); ax[1].set_ylabel("tỷ lệ phát hiện @ FAR 1 %"); ax[0].set_ylim(0.5, 1.02); ax[1].set_ylim(0, 1.05)
    ax[0].legend(fontsize=7)
    save(fig, "cwru_fs")

    # pho minh hoa + bieu do T2/SPE theo thoi gian (can du lieu tho CWRU; bo qua neu chua tai)
    raw_dir = ROOT / "data/external/CWRU_Bearing_NumPy/Data"
    if not raw_dir.exists():
        print("Chua co du lieu tho CWRU (bash scripts/get_cwru.sh) -> giu nguyen hinh cwru_spectra/cwru_monitor")
        if (RES / "figures_data.json").exists():
            out["cwru_monitor_k"] = json.loads((RES / "figures_data.json").read_text()).get("cwru_monitor_k", "?")
        (RES / "figures_data.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        sys.exit(0)
    sys.path.insert(0, str(ROOT / "experiments"))
    from cwru_validation import load_all  # noqa: E402
    normal, faults = load_all(ROOT / "data/external/CWRU_Bearing_NumPy/Data")
    ex = {f["subtype"] + f"_{f['diam']}": f["x"] for f in faults if f["rpm"] == 1797 and f["diam"] == 21}
    fig, ax = plt.subplots(2, 1, figsize=(7, 4.2))
    seg = {"Bình thường": normal[1797][:48000]}
    for key, lab in (("IR_21", "Vòng trong 0,021\""), ("B_21", "Bi 0,021\""), ("OR@6_21", "Vòng ngoài @6 0,021\"")):
        if key in ex:
            seg[lab] = ex[key][:48000]
    for (lab, x), c in zip(seg.items(), (C1, C2, C3, C4)):
        f, Pxx = __import__("scipy.signal", fromlist=["welch"]).welch(x, 48000, nperseg=4096)
        ax[0].semilogy(f / 1000, Pxx, lw=0.7, c=c, label=lab)
        f2, P2 = __import__("scipy.signal", fromlist=["welch"]).welch(
            __import__("lowrank.features", fromlist=["resample_poly_to"]).resample_poly_to(x, 48000, 200), 200, nperseg=128)
        ax[1].semilogy(f2, P2, lw=0.9, c=c, label=lab)
    ax[0].set_xlabel("tần số (kHz) – 48 kHz gốc"); ax[1].set_xlabel("tần số (Hz) – sau khi hạ về 200 Hz")
    for a_ in ax:
        a_.set_ylabel("PSD (g²/Hz)")
    ax[0].legend(fontsize=7, ncol=4)
    fig.tight_layout()
    save(fig, "cwru_spectra")

    # bieu do giam sat: binh thuong (khoi kiem tra) -> loi IR 7 mils o 1797 rpm
    from cwru_validation import prepare  # noqa: E402
    blocks, F_fault = prepare(normal, faults, 48000)
    tr = np.vstack([blocks[r][b] for r in blocks for b in (0, 1, 2)])
    va = np.vstack([blocks[r][3] for r in blocks])
    te = blocks[1797][4]
    ff = next(f["F"] for f in F_fault if f["rpm"] == 1797 and f["subtype"] == "IR" and f["diam"] == 7)
    from sklearn.preprocessing import StandardScaler  # noqa: E402
    sc = StandardScaler().fit(tr)
    mon = PCAMonitor(0.9, alpha=0.01, standardize=False).fit(sc.transform(tr)).calibrate(sc.transform(va))
    seq = sc.transform(np.vstack([te, ff[:len(te)]]))
    t_ax = np.arange(len(seq)) * 0.125
    fig, ax = plt.subplots(2, 1, figsize=(7, 3.4), sharex=True)
    ax[0].semilogy(t_ax, mon.t2(seq), c=C1); ax[0].axhline(mon.t2_emp_, c=C2, ls="--", lw=0.8, label="ngưỡng thực nghiệm")
    ax[0].axhline(mon.t2_limit("F"), c="gray", ls=":", lw=0.8, label="giới hạn F")
    ax[1].semilogy(t_ax, mon.spe(seq), c=C1); ax[1].axhline(mon.spe_emp_, c=C2, ls="--", lw=0.8)
    ax[1].axhline(mon.spe_limit("jm"), c="gray", ls=":", lw=0.8)
    for a_ in ax:
        a_.axvline(len(te) * 0.125, c="k", lw=0.8)
    ax[0].set_ylabel("$T^2$"); ax[1].set_ylabel("SPE"); ax[1].set_xlabel("thời gian (s)")
    ax[0].legend(fontsize=7); ax[0].set_title(f"k = {mon.k_} thành phần; vạch đen: chuyển sang lỗi vòng trong 0,007\"", fontsize=8)
    save(fig, "cwru_monitor")
    out["cwru_monitor_k"] = int(mon.k_)
else:
    out["cwru_monitor_k"] = json.loads((RES / "figures_data.json").read_text()).get("cwru_monitor_k", "?") \
        if (RES / "figures_data.json").exists() else "?"

(RES / "figures_data.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in out.items() if k in ("a2_ipca_rel_diff", "a3", "b6_ks_p", "cwru_monitor_k")}, indent=1))
print(f"xong: {len(list(FIG.glob('*.pdf')))} hinh PDF + {len(list(FIG.glob('*.png')))} hinh PNG trong reports/figures")

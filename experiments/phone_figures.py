"""Hinh va so lieu mo ta cho du lieu dien thoai THAT (Phan D).

Chay sau d_pipeline.py:  python experiments/phone_figures.py
Doc data/manifest.csv + reports/results/phone_{bands,orders}.json
Ghi reports/figures/phone_*.pdf|png va reports/results/phone_figures.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import signal
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import d_pipeline as dp  # noqa: E402
from lowrank import PCAMonitor  # noqa: E402
from lowrank.features import (check_and_resample, estimate_rot_freq, load_phyphox_file,  # noqa: E402
                              phyphox_zip_meta, sliding_windows)

FIG = ROOT / "reports" / "figures"
RES = ROOT / "reports" / "results"
MANIFEST = ROOT / "data" / "manifest.csv"
NOISE_FILE = ROOT / "data" / "raw" / "khac" / "iphone11.zip"   # dien thoai nam yen, khong co quat
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150, "savefig.bbox": "tight"})
COL = {"normal": "#1f4e79", "imbalance": "#c0504d", "loose": "#4f8f3a", "rub": "#b8860b"}
LAB = {"normal": "bình thường", "imbalance": "mất cân bằng", "loose": "lỏng chân đế", "rub": "cọ xát"}
MRK = {1: "o", 2: "s", 3: "^"}
METH = {"pca_t2": "PCA $T^2$", "pca_spe": "PCA SPE", "pca_comb": "PCA $T^2$+SPE", "kpca": "PCA hàm nhân",
        "ae": "Tự mã hóa", "ocsvm": "SVM một lớp", "iforest": "Rừng cô lập", "frot_knn": "Chỉ $f_r$ (đối chứng)"}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=130)
    plt.close(fig)


def describe(acc_u, fs):
    """Thong ke mo ta mot phien (sau khi bo 5 s dau/cuoi)."""
    trim = int(dp.TRIM_S * fs)
    g = acc_u.mean(axis=0)
    body = acc_u[trim:len(acc_u) - trim]
    x = body - body.mean(axis=0)
    fr = estimate_rot_freq(sliding_windows(x, int(dp.WIN_S * fs), int(dp.HOP_S * fs)), fs, dp.F_RANGE)
    f, P = signal.welch(x, fs=fs, nperseg=int(8 * fs), axis=0)
    fr0 = float(np.median(fr))
    band = np.abs(f - fr0) <= 0.4
    amp1 = float(np.sqrt(np.sum(P[band].sum(axis=1)) * (f[1] - f[0])))     # RMS thanh phan 1x (m/s^2)
    return {"fr": fr0, "fr_std": float(np.std(fr)), "rms": float(np.sqrt(np.mean(np.sum(x ** 2, axis=1)))),
            "rms_xyz": np.sqrt(np.mean(x ** 2, axis=0)).tolist(), "amp1": amp1,
            "tilt": float(np.degrees(np.arctan2(np.hypot(g[0], g[1]), abs(g[2])))),
            "f": f, "P": P.sum(axis=1)}


def main():
    if not MANIFEST.exists():
        print("chua co data/manifest.csv -> bo qua hinh du lieu dien thoai")
        return
    rows = dp.read_manifest_rows(MANIFEST)
    S = []
    for r in rows:
        p = dp.resolve(r["file"], MANIFEST.parent)
        t, acc = load_phyphox_file(p)
        acc_u, fs, rep = check_and_resample(t, acc)
        d = describe(acc_u, fs)
        meta = phyphox_zip_meta(p.read_bytes()) if p.suffix.lower() == ".zip" else {}
        S.append({"sid": r["session_id"], "cond": r["condition"], "speed": int(float(r["speed"])),
                  "date": r.get("date", ""), "file": Path(r["file"]).name, "fs": rep["fs_estimated"],
                  "dt_cv": rep["dt_cv"], "gaps": rep["n_gaps"], "duration": rep["duration_s"],
                  "device": meta.get("device", ""), "phyphox": meta.get("phyphox_version", ""),
                  "os": meta.get("os_release", ""), **d})
    out = {"sessions": [{k: v for k, v in s.items() if k not in ("f", "P")} for s in S]}

    # ---- tong hop theo trang thai x toc do
    summ = {}
    for c in ("normal", "imbalance", "loose", "rub"):
        for v in (1, 2, 3):
            g = [s for s in S if s["cond"] == c and s["speed"] == v]
            if g:
                summ[f"{c}|{v}"] = {"n": len(g), "fr_med": float(np.median([s["fr"] for s in g])),
                                    "fr_min": min(s["fr"] for s in g), "fr_max": max(s["fr"] for s in g),
                                    "rms_med": float(np.median([s["rms"] for s in g])),
                                    "rms_min": min(s["rms"] for s in g), "rms_max": max(s["rms"] for s in g)}
    out["by_cond_speed"] = summ
    out["n_sessions"] = len(S)
    out["total_minutes"] = sum(s["duration"] for s in S) / 60
    out["fs"] = [min(s["fs"] for s in S), max(s["fs"] for s in S)]
    out["dt_cv_max"] = max(s["dt_cv"] for s in S)
    out["gaps_total"] = int(sum(s["gaps"] for s in S))
    out["duration_range"] = [min(s["duration"] for s in S), max(s["duration"] for s in S)]
    out["devices"] = sorted({s["device"] for s in S if s["device"]})
    out["phyphox_versions"] = sorted({s["phyphox"] for s in S if s["phyphox"]})
    out["os_releases"] = sorted({s["os"] for s in S if s["os"]})
    out["dates"] = sorted({s["date"][:10] for s in S if s["date"]})
    if NOISE_FILE.exists():
        t, acc = load_phyphox_file(NOISE_FILE)
        acc_u, fs, rep = check_and_resample(t, acc)
        x = acc_u - acc_u.mean(axis=0)
        out["noise_rms"] = float(np.sqrt(np.mean(np.sum(x ** 2, axis=1))))
        out["noise_duration"] = rep["duration_s"]

    # ---- so sanh o CUNG toc do quay (~18,7 Hz): normal toc do 3, imbalance/rub toc do 2, loose toc do 3
    groups = {"normal": [s for s in S if s["cond"] == "normal" and s["speed"] == 3 and abs(s["fr"] - 18.75) < 0.3],
              "imbalance": [s for s in S if s["cond"] == "imbalance" and abs(s["fr"] - 18.75) < 0.3],
              "rub": [s for s in S if s["cond"] == "rub" and abs(s["fr"] - 18.75) < 0.3],
              "loose": [s for s in S if s["cond"] == "loose" and abs(s["fr"] - 18.75) < 0.3]}
    ref_rms = np.median([s["rms"] for s in groups["normal"]])
    ref_a1 = np.median([s["amp1"] for s in groups["normal"]])
    out["matched"] = {c: {"sessions": [s["sid"] for s in g], "fr_med": float(np.median([s["fr"] for s in g])),
                          "rms_med": float(np.median([s["rms"] for s in g])),
                          "rms_ratio": float(np.median([s["rms"] for s in g]) / ref_rms),
                          "amp1_ratio": float(np.median([s["amp1"] for s in g]) / ref_a1)}
                      for c, g in groups.items() if g}

    # ---- Hinh 1: f_r theo thu tu ghi va muc rung theo f_r
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={"width_ratios": [1.35, 1]})
    n_day1 = sum(s["date"].startswith(out["dates"][0]) for s in S) if out["dates"] else 0
    ax[0].axvspan(0.5, n_day1 + 0.5, color="0.9", lw=0)
    for i, s in enumerate(S, 1):
        for a_, y in ((ax[0], s["fr"]),):
            a_.scatter(i, y, c=COL[s["cond"]], marker=MRK[s["speed"]], s=26, edgecolor="k", lw=0.3, zorder=3)
        ax[1].scatter(s["fr"], s["rms"], c=COL[s["cond"]], marker=MRK[s["speed"]], s=26, edgecolor="k", lw=0.3, zorder=3)
    if n_day1:
        ax[0].text(n_day1 / 2 + 0.5, 20.6, out["dates"][0][8:10] + "/" + out["dates"][0][5:7] + " (tối)",
                   ha="center", fontsize=7)
        ax[0].text((n_day1 + len(S)) / 2 + 0.5, 20.6, out["dates"][-1][8:10] + "/" + out["dates"][-1][5:7],
                   ha="center", fontsize=7)
    ax[0].set_xlabel("phiên theo thứ tự ghi"); ax[0].set_ylabel("$f_r$ (Hz)")
    ax[0].set_ylim(10.5, 21.2)
    ax[1].set_yscale("log"); ax[1].set_xlabel("$f_r$ (Hz)"); ax[1].set_ylabel("RMS rung $\\|a-\\bar a\\|$ (m/s²)")
    for s in S:
        if s["cond"] == "normal" and (s["rms"] < 0.15 or s["sid"] in ("s014",)):
            ax[1].annotate(s["sid"], (s["fr"], s["rms"]), xytext=(4, -9 if s["rms"] < 0.15 else 5),
                           textcoords="offset points", fontsize=7)
    hs = [Line2D([], [], ls="", marker="o", mfc=COL[c], mec="k", mew=0.3, label=LAB[c]) for c in COL]
    hs += [Line2D([], [], ls="", marker=MRK[v], mfc="w", mec="k", label=f"mức {v}") for v in (1, 2, 3)]
    ax[0].legend(handles=hs, fontsize=6.5, ncol=2, loc="lower right")
    save(fig, "phone_overview")

    # ---- Hinh 2: pho trung binh o cung f_r ~ 18,7 Hz
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for c in ("normal", "loose", "rub", "imbalance"):
        g = groups.get(c) or []
        if not g:
            continue
        P = np.median(np.vstack([s["P"] for s in g]), axis=0)
        ax.semilogy(g[0]["f"], P, c=COL[c], lw=1.0, label=f"{LAB[c]} ({', '.join(s['sid'] for s in g)})")
    fr0 = out["matched"]["normal"]["fr_med"]
    fsc = round(float(np.median([s["fs"] for s in S])))
    tr = ax.get_xaxis_transform()
    for k in (1, 2):                       # hai bac that duoi Nyquist
        ax.axvline(k * fr0, c="gray", ls=":", lw=0.8)
        ax.text(k * fr0, 1.02, f"{k}$f_r$" if k > 1 else "$f_r$", transform=tr, fontsize=7, ha="center")
    aliases = []
    for k in (3, 4, 5):                    # bac cao hon Nyquist -> chong pho ve |k f_r - n f_s|
        fa = abs(k * fr0 - fsc * round(k * fr0 / fsc))
        if 0.5 < fa < fsc / 2:
            aliases.append((k, fa))
            ax.axvline(fa, c="gray", ls="--", lw=0.8)
            ax.text(fa, 1.02, f"{k}$f_r$*", transform=tr, fontsize=7, ha="center")
    out["aliases"] = [[k, float(fa)] for k, fa in aliases]
    ax.set_xlim(0.5, fsc / 2); ax.set_xlabel("tần số (Hz)   (*: hài bậc cao bị chồng phổ về dưới $f_s/2$)")
    ax.set_ylabel("PSD tổng 3 trục ((m/s²)²/Hz)")
    ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9)
    save(fig, "phone_spectra")

    # ---- Hinh 3: ty le cua so bao dong cua tung phien (chia theo phien, dac trung dai tan)
    for feat in ("bands", "orders"):
        fj = RES / f"phone_{feat}.json"
        if not fj.exists():
            continue
        R = json.loads(fj.read_text(encoding="utf-8"))
        ps = R.get("session_per_session") or []
        if not ps:
            continue
        order = [s["sid"] for s in sorted(S, key=lambda s: (list(COL).index(s["cond"]), s["speed"], s["sid"]))]
        meths = [m for m in METH if any(r["method"] == m for r in ps)]
        M = np.full((len(meths), len(order)), np.nan)
        for r in ps:
            if r["method"] in meths and r["session"] in order:
                M[meths.index(r["method"]), order.index(r["session"])] = r["rate"]
        fig, ax = plt.subplots(figsize=(9.6, 2.9))
        im = ax.imshow(M, aspect="auto", cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
        ax.set_yticks(range(len(meths))); ax.set_yticklabels([METH[m] for m in meths], fontsize=7)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=90, fontsize=5.5)
        ax.grid(False)
        cond_of = {s["sid"]: s["cond"] for s in S}
        start = 0
        for c in COL:
            n = sum(cond_of[o] == c for o in order)
            if n:
                ax.axvline(start - 0.5, c="k", lw=0.8)
                ax.text(start + n / 2 - 0.5, -0.9, LAB[c], ha="center", fontsize=7.5, color=COL[c], weight="bold")
                start += n
        ax.axhline(len(meths) - 1.5, c="k", lw=0.6, ls="--")
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label("tỷ lệ cửa sổ vượt ngưỡng", fontsize=7)
        save(fig, f"phone_alarms_{feat}")

        # chan doan nguong: phien bat thuong nam trong tap kiem dinh lam nguong tang
        folds = R.get("session_folds_pca_comb") or []
        if folds and feat == "bands":
            diag = {}
            for sid in ("s001", "s014"):
                a = [f["thr"] for f in folds if sid in f["val_normal"]]
                b = [f["thr"] for f in folds if sid not in f["val_normal"]]
                if a and b:
                    diag[sid] = {"n_in": len(a), "thr_in": float(np.median(a)), "thr_out": float(np.median(b)),
                                 "ratio": float(np.median(a) / np.median(b))}
            bad = [f for f in folds if {"s001", "s014"} & set(f["val_normal"]) and f.get("dr") is not None]
            ok = [f for f in folds if not {"s001", "s014"} & set(f["val_normal"]) and f.get("dr") is not None]
            if bad and ok:
                diag["bad_folds"] = {"n": len(bad), "n_total": len(folds), "dr_med": float(np.median([f["dr"] for f in bad])),
                                     "dr_max": float(np.max([f["dr"] for f in bad])),
                                     "n_below_10": int(sum(f["dr"] < 0.1 for f in bad)),
                                     "dr_med_others": float(np.median([f["dr"] for f in ok]))}
            out["threshold_diag"] = diag

    # ---- Hinh 4: bieu do giam sat T2/SPE: binh thuong -> mat can bang -> co xat -> long (cung f_r ~ 18,7 Hz)
    show = ["s025", "s032", "s041", "s021"]
    by = {s["sid"]: s for s in S}
    sess_obj = []
    for r in rows:
        p = dp.resolve(r["file"], MANIFEST.parent)
        t, acc = load_phyphox_file(p)
        acc_u, _, _ = check_and_resample(t, acc, fs_target=dp.common_fs([s["fs"] for s in S]))
        sess_obj.append({"session_id": r["session_id"], "condition": r["condition"],
                         "speed": int(float(r["speed"])), "acc": acc_u})
    dp.FS = dp.common_fs([s["fs"] for s in S])
    if all(sid in by for sid in show):
        X, meta, names = dp.featurize(sess_obj, "bands")
        sid = meta[:, 0]
        normals = [s for s in S if s["cond"] == "normal" and s["sid"] != show[0]]
        # quy tac co dinh (khong phu thuoc ket qua): nguong dat tren phien binh thuong GHI GAN NHAT o moi muc
        # toc do (giong trien khai: hieu chinh ngay truoc khi giam sat); cac phien binh thuong con lai de khop
        val = [max((s for s in normals if s["speed"] == v), key=lambda s: s["date"])["sid"] for v in (1, 2, 3)]
        fit = [s["sid"] for s in normals if s["sid"] not in val]
        sc = StandardScaler().fit(X[np.isin(sid, fit)])
        mon = PCAMonitor(0.9, alpha=0.01, standardize=False).fit(sc.transform(X[np.isin(sid, fit)]))
        mon.calibrate(sc.transform(X[np.isin(sid, val)]))
        segs = [sc.transform(X[sid == s]) for s in show]
        Z = np.vstack(segs)
        t2, spe = mon.t2(Z), mon.spe(Z)
        edges = np.cumsum([0] + [len(z) for z in segs])
        tt = np.arange(len(Z)) * dp.HOP_S + dp.WIN_S / 2
        fig, ax = plt.subplots(2, 1, figsize=(7.4, 3.6), sharex=True)
        for a_, y, thr in ((ax[0], t2, mon.t2_emp_), (ax[1], spe, mon.spe_emp_)):
            a_.semilogy(tt, y, c="#1f4e79", lw=0.8)
            a_.axhline(thr, c="#c0504d", ls="--", lw=0.9)
            for e in edges[1:-1]:
                a_.axvline(tt[e] - dp.HOP_S / 2, c="k", lw=0.7)
        ymax = ax[0].get_ylim()[1]
        for j, s in enumerate(show):
            ax[0].text((tt[edges[j]] + tt[edges[j + 1] - 1]) / 2, ymax, f"{LAB[by[s]['cond']]} ({s})",
                       ha="center", va="bottom", fontsize=7, color=COL[by[s]["cond"]])
        ax[0].set_ylabel("$T^2$"); ax[1].set_ylabel("SPE"); ax[1].set_xlabel("thời gian ghép nối (s)")
        save(fig, "phone_monitor")
        info = {"fit": fit, "val": [str(v) for v in val], "k": int(mon.k_), "show": show,
                "explained": float(np.sum(mon.pca_.explained_variance_ratio_)), "segments": {}}
        for j, s in enumerate(show):
            z = segs[j]
            st2, sspe = mon.t2(z), mon.spe(z)
            w = int(np.argmax(np.maximum(st2 / mon.t2_emp_, sspe / mon.spe_emp_)))
            ct2 = mon.contributions_t2(z[w])[0]
            cspe = mon.contributions(z[w])[0]
            info["segments"][s] = {
                "frac_t2": float(np.mean(st2 > mon.t2_emp_)), "frac_spe": float(np.mean(sspe > mon.spe_emp_)),
                "median_t2_ratio": float(np.median(st2) / mon.t2_emp_),
                "median_spe_ratio": float(np.median(sspe) / mon.spe_emp_),
                "top_t2": [[names[i], float(ct2[i] / ct2.sum())] for i in np.argsort(ct2)[::-1][:3]],
                "top_spe": [[names[i], float(cspe[i] / cspe.sum())] for i in np.argsort(cspe)[::-1][:3]]}
        out["monitor"] = info
    (RES / "phone_figures.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("xong hinh du lieu dien thoai:", ", ".join(sorted(p.stem for p in FIG.glob("phone_*.pdf"))))


if __name__ == "__main__":
    main()

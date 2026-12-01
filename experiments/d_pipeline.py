"""Phan D - pipeline phat hien bat thuong thiet bi quay.

Cach dung:
  python experiments/d_pipeline.py --synthetic          # chay thu tren du lieu mo phong
  python experiments/d_pipeline.py --manifest data/manifest.csv

manifest.csv (moi dong = MOT phien ghi, mot file phyphox):
  file,session_id,condition,speed,date,phone,notes
  data/raw/s01_normal_v1.csv,s01,normal,1,2026-11-25,A,lan 1
  data/raw/s02_imbalance_v2.csv,s02,imbalance,2,2026-11-25,A,1.2 g bang dinh, canh so 2
condition thuoc {normal, imbalance, loose, rub}; speed thuoc {1,2,3}.

Quy trinh chong ro ri (quan trong nhat de duoc diem cao):
  * Chia theo PHIEN (GroupKFold theo session_id), khong chia theo cua so: cac cua so chong lap
    cua cung mot ban ghi gan nhu giong nhau.
  * Mo hinh chi huan luyen tren cua so 'normal' cua cac phien huan luyen.
  * Nguong bao dong va so thanh phan k chon tren tap kiem dinh (phien rieng), khong nhin tap kiem tra.
  * Chuan hoa (mean/std) uoc luong chi tu du lieu huan luyen (nam trong PCAMonitor).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lowrank import PCAMonitor, KernelPCA  # noqa: E402
from lowrank.features import (check_and_resample, estimate_fs, estimate_rot_freq,  # noqa: E402
                              load_phyphox_file, order_features, sliding_windows, window_features)
from lowrank.simulate import simulate_fan  # noqa: E402

warnings.filterwarnings("ignore", message="Stochastic Optimizer")

ROOT = Path(__file__).resolve().parents[1]
FS = 200.0          # du lieu that: dat lai = fs thap nhat giua cac phien (xem common_fs)
WIN_S, HOP_S = 2.0, 1.0   # cua so 2 s, chong lap 50 %  -> do phan giai tan so 0.5 Hz
TRIM_S = 5.0        # bo 5 s dau/cuoi (qua do khi bat may, cham tay vao dien thoai)
TARGET_FAR = 0.01   # ty le bao dong gia muc tieu khi dat nguong
SEEDS = [0, 1, 2, 3, 4]
F_RANGE = (8.0, 22.0)   # dai tim tan so quay f_r (Hz); quat cua nhom: 11-20,3 Hz o 3 muc toc do
ORDERS_ALL = (0.5, 1, 1.5, 2, 3, 4, 5, 6)
BW_ORDER = 0.15
GAP_HZ = 0.3        # phien loi "cung toc do" voi du lieu huan luyen neu |f_r - f_r(phien normal gan nhat)| <= 0.3 Hz
K_OF_M = (3, 5)     # luat bao dong: >= 3 trong 5 cua so lien tiep vuot nguong


def valid_orders(fs=None):
    """Chi giu cac bac k ma ca dai [k - bw, k + bw] * f_r_max nam duoi Nyquist (tranh dac trung = 0 o toc do cao)."""
    fs = FS if fs is None else fs
    return tuple(o for o in ORDERS_ALL if (o + BW_ORDER) * F_RANGE[1] < fs / 2)


# ------------------------------------------------------------------ du lieu
def build_synthetic(n_sessions_per=6, rng=0):
    rng = np.random.default_rng(rng)
    speeds = {1: 900, 2: 1100, 3: 1300}
    sessions = []
    sid = 0
    for cond, n_s in [("normal", n_sessions_per * 2), ("imbalance", n_sessions_per),
                      ("loose", n_sessions_per), ("rub", n_sessions_per)]:
        for i in range(n_s):
            sp = 1 + i % 3
            rpm = speeds[sp] * rng.uniform(0.97, 1.03)
            t, acc = simulate_fan(cond, rpm, fs=FS, duration=60, severity=rng.uniform(0.3, 1.0), rng=rng)
            sessions.append(dict(session_id=f"s{sid:03d}", condition=cond, speed=sp, t=t, acc=acc))
            sid += 1
    return sessions


CONDITIONS = ("normal", "imbalance", "loose", "rub")


def read_manifest_rows(path):
    """Doc manifest.csv; chiu duoc BOM va dau ';' (Excel ban tieng Viet luu CSV bang ';')."""
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    delim = max((",", ";", "\t"), key=lines[0].count)
    rows = []
    for r in csv.DictReader(lines, delimiter=delim):
        r = {(k or "").strip(): (v or "").strip() for k, v in r.items()}
        if r.get("file"):
            rows.append(r)
    return rows


def resolve(p, manifest_dir=None):
    """Duong dan trong manifest: thu lan luot tu thu muc goc du an, thu muc chua manifest, thu muc hien tai."""
    p = Path(p)
    if p.is_absolute():
        return p
    for base in (ROOT, manifest_dir, Path.cwd()):
        if base is not None and (Path(base) / p).exists():
            return Path(base) / p
    return ROOT / p


def common_fs(fs_list, cap=500.0):
    """fs chung = fs thap nhat giua cac phien, lam tron xuong boi so 10 Hz (5 Hz neu < 100 Hz), toi da `cap`.

    Moi phien duoc dua ve CUNG fs (co loc chong chong pho) de dac trung so sanh duoc voi nhau.
    """
    # dung sai 2 %: phien do ra 199,6 Hz (do rung thoi gian) van tinh la 200 Hz, khong bi ha xuong 190 Hz
    f = min(fs_list) * 1.02
    step = 10 if f >= 100 else 5
    return float(min(cap, step * np.floor(f / step)))


def check_design(sessions):
    """Dieu kien toi thieu de chay giao thuc danh gia; tra ve danh sach loi (rong = dat)."""
    cond = [s["condition"] for s in sessions]
    errs = []
    if len(cond) < 5:
        errs.append(f"cần ít nhất 5 phiên (hiện có {len(cond)})")
    n_norm = cond.count("normal")
    if n_norm < 3:
        errs.append(f"cần ít nhất 3 phiên normal (hiện có {n_norm})")
    if len(cond) - n_norm < 1:
        errs.append("cần ít nhất 1 phiên lỗi (imbalance/loose/rub)")
    bad = sorted(set(cond) - set(CONDITIONS))
    if bad:
        errs.append(f"trạng thái không hợp lệ: {bad} (chỉ nhận {list(CONDITIONS)})")
    return errs


def load_manifest(path):
    global FS
    rows = read_manifest_rows(path)
    loaded = []
    for row in rows:
        t, acc = load_phyphox_file(resolve(row["file"], Path(path).resolve().parent))
        loaded.append((row, t, acc))
    if not loaded:
        return []
    FS = common_fs([estimate_fs(t) for _, t, _ in loaded])
    print(f"fs chung cho moi phien: {FS:.0f} Hz")
    sessions = []
    for row, t, acc in loaded:
        acc_u, _, rep = check_and_resample(t, acc, fs_target=FS)
        if rep.get("warning") or rep["n_gaps"]:
            print(f"[canh bao] {row['file']}: {rep}")
        sessions.append(dict(session_id=row["session_id"], condition=row["condition"],
                             speed=int(float(row["speed"])), t=None, acc=acc_u,
                             date=row.get("date", ""), file=Path(row["file"]).name))
    return sessions


def clean_json(o):
    """NaN/inf -> null: JSON chuan (trinh duyet khong doc duoc NaN)."""
    if isinstance(o, dict):
        return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def featurize(sessions, kind="bands"):
    """-> X (n_cua_so, n_dac_trung), meta (session_id, condition, speed, j, f_r cua cua so), ten dac trung."""
    X, meta = [], []
    win, hop, trim = int(WIN_S * FS), int(HOP_S * FS), int(TRIM_S * FS)
    for s in sessions:
        acc = s["acc"][trim:-trim] if len(s["acc"]) > 3 * trim else s["acc"]
        W = sliding_windows(acc, win, hop)
        fr = estimate_rot_freq(W, FS, F_RANGE)
        if kind == "bands":
            F, names = window_features(W, FS)
        else:
            F, names = order_features(W, FS, orders=valid_orders(), f_range=F_RANGE, bw_order=BW_ORDER)
        X.append(F)
        meta += [(s["session_id"], s["condition"], s["speed"], j, float(fr[j])) for j in range(len(F))]
    meta = np.array(meta, dtype=object)
    return np.vstack(X), meta, names


# ------------------------------------------------------------------ bo phat hien
class Detector:
    """Giao dien chung: fit(X_normal) ; score(X) -> diem cang cao cang bat thuong."""

    def __init__(self, kind, seed=0, k=0.9):
        self.kind, self.seed, self.k = kind, seed, k

    def fit(self, X):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        if self.kind in ("pca_t2", "pca_spe", "pca_comb"):
            self.m = PCAMonitor(self.k, standardize=False).fit(Z)
            if self.kind == "pca_comb":  # T2/UCL + SPE/UCL: ket hop 2 thong ke da chuan hoa
                self.ucl = (self.m.t2_limit("F"), self.m.spe_limit("jm"))
        elif self.kind == "kpca":
            self.m = KernelPCA(20).fit(Z[np.random.default_rng(self.seed).permutation(len(Z))[:2000]])
        elif self.kind == "ocsvm":
            self.m = OneClassSVM(nu=0.05, gamma="scale").fit(Z)
        elif self.kind == "iforest":
            self.m = IsolationForest(n_estimators=300, random_state=self.seed).fit(Z)
        elif self.kind == "knn":
            self.m = NearestNeighbors(n_neighbors=5).fit(Z)
        elif self.kind == "ae":
            h = max(4, Z.shape[1] // 4)
            self.m = MLPRegressor(hidden_layer_sizes=(2 * h, h, 2 * h), max_iter=500, early_stopping=True,
                                  random_state=self.seed).fit(Z, Z)
        return self

    def score(self, X):
        Z = self.sc.transform(X)
        if self.kind == "pca_t2":
            return self.m.t2(Z)
        if self.kind == "pca_spe":
            return self.m.spe(Z)
        if self.kind == "pca_comb":
            return np.maximum(self.m.t2(Z) / self.ucl[0], self.m.spe(Z) / self.ucl[1])
        if self.kind == "kpca":
            return self.m.reconstruction_error(Z)
        if self.kind in ("ocsvm", "iforest"):
            return -self.m.score_samples(Z)
        if self.kind == "knn":
            return self.m.kneighbors(Z)[0].mean(axis=1)
        if self.kind == "ae":
            return np.sum((self.m.predict(Z) - Z) ** 2, axis=1)


METHODS = ["pca_t2", "pca_spe", "pca_comb", "kpca", "ae", "ocsvm", "iforest"]
# moc doi chung "loi tat": bo phat hien CHI biet tan so quay f_r cua cua so (k-NN 1 chieu).
# Neu no cung dat diem cao thi du lieu co yeu to gay nhieu: phien loi ghi o toc do khac phien binh thuong.
BASELINES = ["frot_knn"]


def alarm_runs(scores, thr, k_of_m=K_OF_M):
    """Mang bool: cua so i bao dong neu >= k trong m cua so lien tiep (ket thuc tai i) vuot nguong."""
    k, m = k_of_m
    over = (np.asarray(scores) > thr).astype(int)
    return np.convolve(over, np.ones(m, int), "full")[: len(over)] >= k


def detection_delay(scores, thr, hop_s=HOP_S, k_of_m=K_OF_M):
    """So giay tu dau doan loi den bao dong dau tien theo luat k-trong-m cua so lien tiep."""
    hit = np.where(alarm_runs(scores, thr, k_of_m))[0]
    return (hit[0] + 1) * hop_s if len(hit) else np.inf


def evaluate(X, meta, seed, split="session"):
    """Mot lan chay (mot hat giong). Tra ve (ket qua gop theo phuong phap, ban ghi tung phien kiem tra)."""
    sid, cond, speed = meta[:, 0], meta[:, 1], meta[:, 2].astype(int)
    fr = meta[:, 4].astype(float)
    is_fault = (cond != "normal").astype(int)
    sess_fr = {s: float(np.median(fr[sid == s])) for s in np.unique(sid)}
    rng = np.random.default_rng(seed)
    uniq = np.unique(sid)
    perm = {s: i for i, s in enumerate(rng.permutation(uniq))}
    groups = np.array([perm[s] for s in sid])
    methods = METHODS + BASELINES
    out = {m: {"auc": [], "dr": [], "far": [], "delay": [], "dr_by": {}, "far_sess": [], "dr_sess": [],
               "dr_matched": [], "dr_unmatched": []} for m in methods}
    records, folds_info = [], []
    if split == "session":
        folds = [(tr, te, None) for tr, te in GroupKFold(5).split(X, groups=groups)]
    elif split == "speed":  # bo-mot-toc-do (do ben khi toc do thay doi)
        folds = [(np.where(speed != v)[0], np.where(speed == v)[0], None) for v in np.unique(speed)]
    else:  # 'speed_recal': nhu 'speed' nhung nguong dat lai tren 1 phien binh thuong cua toc do moi
        folds = []
        for v in np.unique(speed):
            norm_v = np.unique(sid[(speed == v) & (is_fault == 0)])
            rec = set(rng.choice(norm_v, size=1, replace=False))
            folds.append((np.where(speed != v)[0], np.where((speed == v) & ~np.isin(sid, list(rec)))[0], rec))
    for tr_idx, te_idx, recal_s in folds:
        in_tr = np.isin(np.arange(len(X)), tr_idx)
        if recal_s is None:
            # tach tap kiem dinh (theo phien) tu phan huan luyen de dat nguong
            tr_s = np.unique(sid[tr_idx])
            val_s = set(rng.choice(tr_s, size=max(1, len(tr_s) // 5), replace=False))
            val_mask = np.isin(sid, list(val_s)) & in_tr
        else:  # mo hinh giu nguyen, chi nguong lay tu phien hieu chinh (khong nam trong tap kiem tra)
            val_mask = np.isin(sid, list(recal_s))
        fit_mask = in_tr & ~val_mask & (is_fault == 0)
        val_norm = val_mask & (is_fault == 0)
        te = np.zeros(len(X), bool)
        te[te_idx] = True
        if val_norm.sum() == 0 or fit_mask.sum() < 10:
            continue
        fit_fr = np.array([sess_fr[s] for s in np.unique(sid[fit_mask])])
        for mth in methods:
            Xm = fr[:, None] if mth == "frot_knn" else X
            det = Detector("knn" if mth == "frot_knn" else mth, seed).fit(Xm[fit_mask])
            thr = np.quantile(det.score(Xm[val_norm]), 1 - TARGET_FAR)
            s_all = np.full(len(X), np.nan)
            s_all[te] = det.score(Xm[te])
            s_te, y_te = s_all[te], is_fault[te]
            if mth == "pca_comb":   # luu de chan doan do on dinh cua nguong giua cac phan gap
                folds_info.append({"val_normal": sorted(map(str, np.unique(sid[val_norm]))), "thr": float(thr),
                                   "test": sorted(map(str, np.unique(sid[te]))),
                                   "dr": float(np.mean(s_te[y_te == 1] > thr)) if y_te.sum() else None})
            r = out[mth]
            if 0 < y_te.sum() < len(y_te):
                r["auc"].append(roc_auc_score(y_te, s_te))
            if y_te.sum():
                r["dr"].append(np.mean(s_te[y_te == 1] > thr))
            if (y_te == 0).sum():
                r["far"].append(np.mean(s_te[y_te == 0] > thr))
            for c in ("imbalance", "loose", "rub"):
                mk = cond[te] == c
                if mk.any():
                    r["dr_by"].setdefault(c, []).append(np.mean(s_te[mk] > thr))
            matched, unmatched = [], []
            for s in np.unique(sid[te]):
                sc = s_all[sid == s]                     # cac cua so cua phien theo thu tu thoi gian
                alarm = bool(alarm_runs(sc, thr).any())
                gap = float(np.min(np.abs(fit_fr - sess_fr[s])))
                rec = {"method": mth, "session": str(s), "condition": str(cond[sid == s][0]),
                       "speed": int(speed[sid == s][0]), "fr": sess_fr[s], "gap": gap,
                       "rate": float(np.mean(sc > thr)), "alarm": alarm}
                if rec["condition"] == "normal":
                    r["far_sess"].append(alarm)
                else:
                    r["dr_sess"].append(alarm)
                    d = detection_delay(sc, thr)
                    r["delay"].append(d)
                    rec["delay"] = d
                    (matched if gap <= GAP_HZ else unmatched).append(sc > thr)
                records.append(rec)
            if matched:
                r["dr_matched"].append(float(np.mean(np.concatenate(matched))))
            if unmatched:
                r["dr_unmatched"].append(float(np.mean(np.concatenate(unmatched))))
    return out, records, folds_info


def _ms(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (np.nan, np.nan)


def summarize(runs):
    """runs: list (out, records) cua 5 hat giong -> trung binh +/- do lech chuan giua cac lan chay."""
    table = {}
    for mth in METHODS + BASELINES:
        res = [r[0][mth] for r in runs]
        row = {}
        for key in ("auc", "dr", "far", "dr_matched", "dr_unmatched"):
            row[key] = _ms([np.mean(r[key]) for r in res if r[key]])
        # ty le phien binh thuong co it nhat 1 bao dong (3/5) va ty le phien loi duoc bao dong
        row["far_session"] = _ms([np.mean(r["far_sess"]) for r in res if r["far_sess"]])
        row["dr_session"] = _ms([np.mean(r["dr_sess"]) for r in res if r["dr_sess"]])
        # do tre: trung vi tren cac phien loi DA duoc bao dong (ty le bao dong xem dr_session)
        dl = [np.median(f) for r in res if len(f := [d for d in r["delay"] if np.isfinite(d)])]
        row["delay_median_s"] = _ms(dl)
        for c in ("imbalance", "loose", "rub"):
            row[f"dr_{c}"] = _ms([np.mean(r["dr_by"][c]) for r in res if c in r["dr_by"]])
        table[mth] = row
    return table


def per_session(runs):
    """Gop ban ghi tung phien qua cac hat giong: ty le cua so vuot nguong, ty le lan bao dong, do tre trung vi."""
    acc = {}
    for run in runs:
        for rec in run[1]:
            acc.setdefault((rec["method"], rec["session"]), []).append(rec)
    rows = []
    for (mth, s), recs in sorted(acc.items()):
        d = [r["delay"] for r in recs if "delay" in r]
        rows.append({"method": mth, "session": s, "condition": recs[0]["condition"], "speed": recs[0]["speed"],
                     "fr": recs[0]["fr"], "gap": float(np.mean([r["gap"] for r in recs])),
                     "rate": float(np.mean([r["rate"] for r in recs])),
                     "alarm": float(np.mean([r["alarm"] for r in recs])),
                     "delay": float(np.median(d)) if d else None})
    return rows


def print_table(table, title):
    print(f"\n== {title} ==")
    cols = ["auc", "dr", "far", "far_session", "dr_imbalance", "dr_loose", "dr_rub", "dr_matched",
            "delay_median_s"]
    print(f"{'phuong phap':10s} " + " ".join(f"{c:>17s}" for c in cols))
    for mth, row in table.items():
        print(f"{mth:10s} " + " ".join(f"{row[c][0]:8.3f}+/-{row[c][1]:6.3f}" for c in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--features", choices=["bands", "orders"], default="bands",
                    help="bands: nang luong dai tan co dinh; orders: bien do theo bac k*f_r")
    ap.add_argument("--out", default="reports/d_results.json")
    a = ap.parse_args()
    sessions = build_synthetic() if a.synthetic else load_manifest(a.manifest)
    errs = check_design(sessions)
    if errs:
        print("KHONG DU DU LIEU DE DANH GIA:\n  - " + "\n  - ".join(errs))
        sys.exit(2)
    X, meta, names = featurize(sessions, a.features)
    print(f"{len(sessions)} phien, {X.shape[0]} cua so, {X.shape[1]} dac trung")
    cond, speed = meta[:, 1], meta[:, 2].astype(int)
    fr = meta[:, 4].astype(float)
    res = {"meta": {
        "synthetic": bool(a.synthetic), "features": a.features, "n_features": int(X.shape[1]),
        "feature_names": list(names), "orders": list(valid_orders()) if a.features == "orders" else None,
        "f_range": list(F_RANGE), "gap_hz": GAP_HZ, "target_far": TARGET_FAR, "k_of_m": list(K_OF_M),
        "n_sessions": len(sessions), "n_windows": int(X.shape[0]), "fs": FS, "win_s": WIN_S, "hop_s": HOP_S,
        "trim_s": TRIM_S, "seeds": SEEDS,
        "sessions": [{"session_id": s["session_id"], "condition": s["condition"], "speed": s["speed"],
                      "date": s.get("date", ""), "file": s.get("file", ""),
                      "fr": float(np.median(fr[meta[:, 0] == s["session_id"]])),
                      "n_windows": int(np.sum(meta[:, 0] == s["session_id"]))} for s in sessions],
        "sessions_by": {f"{c}|{v}": int(len({s["session_id"] for s in sessions if s["condition"] == c and s["speed"] == v}))
                        for c in sorted(set(cond)) for v in sorted(set(speed))},
        "windows_by_condition": {c: int(np.sum(cond == c)) for c in sorted(set(cond))},
    }}
    for split in ("session", "speed", "speed_recal"):
        if split != "session" and len(set(speed)) < 2:
            res[split] = {}
            print("\nBo qua bo-mot-toc-do: can du lieu o it nhat 2 toc do")
            continue
        runs = [evaluate(X, meta, s, split) for s in SEEDS]
        res[split] = summarize(runs)
        res[f"{split}_per_session"] = per_session(runs)
        res[f"{split}_folds_pca_comb"] = [dict(f, seed=sd) for sd, r in zip(SEEDS, runs) for f in r[2]]
        print_table(res[split], {"session": "chia theo phien (5 gap x 5 hat giong)",
                                 "speed": "bo-mot-toc-do (do ben theo toc do quay)",
                                 "speed_recal": "bo-mot-toc-do, nguong hieu chinh lai tren 1 phien normal"}[split])
    Path(a.out).parent.mkdir(exist_ok=True, parents=True)
    Path(a.out).write_text(json.dumps(clean_json(res), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nda luu {a.out}")


if __name__ == "__main__":
    main()

"""Tinh toan cho giao dien web: xem tin hieu/pho cua mot phien va bieu do giam sat T^2/SPE.

Giam sat dung DUNG cai dat cua Phan A (lowrank.PCAMonitor) va DUNG dac trung cua Phan D (d_pipeline):
  - mo hinh hoc tu cac phien binh thuong KHAC phien dang xem (khong ro ri),
  - nguong = phan vi 99 % tren phien kiem dinh = phien binh thuong ghi GAN NHAT o moi muc toc do
    (quy tac co dinh, giong hinh trong bao cao; bao dong gia muc tieu 1 % moi cua so),
  - bao dong khi >= 3 trong 5 cua so lien tiep vuot nguong (T^2 hoac SPE).
"""
from __future__ import annotations

import functools
import glob
import re
import threading
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.preprocessing import StandardScaler

from experiments import d_pipeline as dp
from lowrank import PCAMonitor
from lowrank.features import check_and_resample, estimate_fs, estimate_rot_freq, load_phyphox_file, sliding_windows

_FS_LOCK = threading.Lock()


def _lst(a, nd=None):
    a = np.asarray(a, dtype=float)
    return (np.round(a, nd) if nd is not None else a).tolist()


# ------------------------------------------------------------------ doc phien (co bo nho dem)
@functools.lru_cache(maxsize=64)
def _load(path_str: str, mtime_ns: int):
    return load_phyphox_file(path_str)


def load_session(path: Path):
    return _load(str(path), path.stat().st_mtime_ns)


@functools.lru_cache(maxsize=256)
def _phone_feats(path_str: str, mtime_ns: int, kind: str, fs: float):
    t, acc = _load(path_str, mtime_ns)
    acc_u, _, _ = check_and_resample(t, acc, fs_target=fs)
    with _FS_LOCK:                       # featurize doc bien toan cuc dp.FS
        old, dp.FS = dp.FS, fs
        try:
            F, _, names = dp.featurize([{"session_id": "x", "condition": "?", "speed": 0, "acc": acc_u}], kind)
        finally:
            dp.FS = old
    return F, tuple(names)


def _session_or_error(store, sid):
    row = store.get(sid)
    if row is None:
        raise ValueError(f"không tìm thấy phiên {sid}")
    p = store.path_of(row)
    if not p.exists():
        raise ValueError(f"không tìm thấy file của phiên {sid}: {row['file']}")
    return row, p


# ------------------------------------------------------------------ xem mot phien
def session_view(store, sid: str, seconds: float = 10.0) -> dict:
    row, p = _session_or_error(store, sid)
    t, acc = load_session(p)
    acc_u, fs, rep = check_and_resample(t, acc)
    x = acc_u - acc_u.mean(axis=0)                     # bo thanh phan tinh (trong luc)
    trim = int(dp.TRIM_S * fs)
    body = x[trim:len(x) - trim] if len(x) > 3 * trim else x
    seg = body[: int(seconds * fs)]
    step = max(1, len(seg) // 2500)
    tt = (np.arange(len(seg)) + (trim if len(x) > 3 * trim else 0)) / fs
    nper = int(min(len(body), 4 * fs))
    f, P = signal.welch(body, fs=fs, nperseg=nper, axis=0)
    keep = f >= 0.5
    f, P = f[keep], P[keep]
    stride = max(1, len(f) // 1500)
    f_rot = None
    win = int(2 * fs)
    if len(body) >= win:
        f_rot = float(np.median(estimate_rot_freq(sliding_windows(body, win, win // 2), fs, dp.F_RANGE)))
    rms = np.sqrt(np.mean(body ** 2, axis=0))
    return {"session": row, "fs": fs, "quality": store.quality(row), "duration": rep["duration_s"],
            "t": _lst(tt[::step], 4), "x": _lst(seg[::step, 0], 5), "y": _lst(seg[::step, 1], 5),
            "z": _lst(seg[::step, 2], 5), "f": _lst(f[::stride], 3),
            "pxx": {k: _lst(P[::stride, i]) for i, k in enumerate("xyz")},
            "f_rot": f_rot, "rpm": f_rot * 60 if f_rot else None, "rms": _lst(rms, 4)}


# ------------------------------------------------------------------ giam sat T^2 / SPE
def _monitor(F_fit, F_val, F_test, names, hop, win, change_at=None) -> dict:
    sc = StandardScaler().fit(F_fit)
    mon = PCAMonitor(0.9, alpha=0.01, standardize=False).fit(sc.transform(F_fit)).calibrate(sc.transform(F_val))
    Z = sc.transform(F_test)
    t2, spe = mon.t2(Z), mon.spe(Z)
    over_t2, over_spe = t2 > mon.t2_emp_, spe > mon.spe_emp_
    raw = over_t2 | over_spe
    run = np.convolve(raw.astype(int), np.ones(5, dtype=int), "full")[: len(raw)]
    alarm = run >= 3                                           # luat 3 trong 5 cua so lien tiep
    times = np.arange(len(Z)) * hop + win / 2
    before = times < change_at if change_at is not None else np.zeros(len(Z), bool)
    after = ~before
    first = times[after & alarm]
    score = np.maximum(t2 / mon.t2_emp_, spe / mon.spe_emp_)
    w = int(np.argmax(score))

    def top(c):
        share = c / c.sum() if c.sum() > 0 else c
        return [{"name": names[i], "share": float(share[i])} for i in np.argsort(share)[::-1][:8]]
    return {
        "time": _lst(times, 3), "t2": _lst(t2), "spe": _lst(spe), "alarm": alarm.tolist(),
        "over_t2": int(over_t2[after].sum()), "over_spe": int(over_spe[after].sum()),
        "t2_thr": float(mon.t2_emp_), "spe_thr": float(mon.spe_emp_),
        "t2_F": float(mon.t2_limit("F")), "spe_JM": float(mon.spe_limit("jm")),
        "k": int(mon.k_), "explained": float(np.sum(mon.pca_.explained_variance_ratio_)),
        "n_fit": int(len(F_fit)), "n_val": int(len(F_val)), "hop": hop, "win": win, "change_at": change_at,
        "rate_before": float(raw[before].mean()) if before.any() else None,
        "rate_after": float(raw[after].mean()) if after.any() else None,
        "alarm_after": float(alarm[after].mean()) if after.any() else None,
        "first_alarm_s": float(first[0]) if len(first) else None,
        "worst_time": float(times[w]), "worst_t2_ratio": float(t2[w] / mon.t2_emp_),
        "worst_spe_ratio": float(spe[w] / mon.spe_emp_),
        "contrib_t2": top(mon.contributions_t2(Z[w])[0]),     # tong = T^2 cua cua so do
        "contrib_spe": top(mon.contributions(Z[w])[0]),       # tong = SPE cua cua so do
    }


def phone_monitor(store, sid: str, kind: str = "orders") -> dict:
    if kind not in ("orders", "bands"):
        raise ValueError("kiểu đặc trưng phải là 'orders' hoặc 'bands'")
    row, _ = _session_or_error(store, sid)
    rows = [r for r in store.rows() if store.path_of(r).exists()]
    normals = [r for r in rows if r["condition"] == "normal" and r["session_id"] != sid]
    if len(normals) < 2:
        raise ValueError(f"cần ít nhất 2 phiên normal khác phiên {sid} để huấn luyện (hiện có {len(normals)})")
    fs = dp.common_fs([estimate_fs(load_session(store.path_of(r))[0]) for r in rows])

    def feats(r):
        p = store.path_of(r)
        return _phone_feats(str(p), p.stat().st_mtime_ns, kind, fs)

    # kiem dinh: phien binh thuong ghi gan nhat o moi muc toc do (sap theo ngay ghi roi ma phien)
    key = lambda r: (r.get("date", ""), r["session_id"])  # noqa: E731
    val = [max(g, key=key) for v in sorted({r["speed"] for r in normals})
           if len(g := [r for r in normals if r["speed"] == v]) >= 2]
    if not val:                                            # qua it phien: lay phien gan nhat
        val = [max(normals, key=key)]
    fit = [r for r in normals if r not in val]
    F_fit = np.vstack([feats(r)[0] for r in fit])
    F_val = np.vstack([feats(r)[0] for r in val])
    F_test, names = feats(row)
    if len(F_fit) < 10 or len(F_test) == 0:
        raise ValueError("quá ít cửa sổ dữ liệu (các phiên quá ngắn?)")
    res = _monitor(F_fit, F_val, F_test, names, dp.HOP_S, dp.WIN_S)
    warn = []
    if len(fit) < 4:
        warn.append(f"mô hình chỉ học từ {len(fit)} phiên bình thường")
    if len(F_val) < 100:
        warn.append(f"ngưỡng ước lượng từ {len(F_val)} cửa sổ kiểm định (phân vị 99 % cần ≳ 100)")
    res.update(source="phone", session=row, fs=fs, kind=kind, warning="; ".join(warn),
               fit_sessions=[r["session_id"] for r in fit], val_sessions=[r["session_id"] for r in val])
    return res


# ------------------------------------------------------------------ CWRU (du lieu that, kiem dinh ngoai)
LOADS = (1797, 1772, 1750, 1730)


def cwru_dir(root) -> Path:
    return Path(root) / "data" / "external" / "CWRU_Bearing_NumPy" / "Data"


def cwru_options(root) -> dict:
    d = cwru_dir(root)
    if not d.exists():
        return {"available": False, "faults": [], "default": None}
    names = sorted(Path(p).stem for p in glob.glob(str(d / "*" / "*_DE48.npz")))
    return {"available": bool(names), "faults": names,
            "default": "1797_IR_7_DE48" if "1797_IR_7_DE48" in names else (names[0] if names else None)}


@functools.lru_cache(maxsize=64)
def _cwru_feats(path_str: str, block):
    from experiments import cwru_validation as cv
    x = np.load(path_str)["DE"].ravel().astype(float)
    if block is not None:
        edges = np.linspace(0, len(x), cv.N_BLOCKS + 1).astype(int)
        x = x[edges[block]:edges[block + 1]]
    F, names = cv.feats(x, cv.FS0)
    return F, tuple(re.sub(r"_x$", "", n) for n in names)


def cwru_monitor(root, fault: str) -> dict:
    from experiments import cwru_validation as cv
    d = cwru_dir(root)
    m = re.fullmatch(r"(\d{4})_(IR|B|OR@\d+)_(\d+)_DE48", fault or "")
    if not m:
        raise ValueError("tên bản ghi lỗi không hợp lệ (dạng 1797_IR_7_DE48)")
    hits = glob.glob(str(d / "*" / f"{fault}.npz"))
    if not hits:
        raise ValueError(f"không tìm thấy {fault}.npz trong dữ liệu CWRU")
    normal = {L: d / f"{L} RPM" / f"{L}_Normal.npz" for L in LOADS}
    missing = [str(p.name) for p in normal.values() if not p.exists()]
    if missing:
        raise ValueError(f"thiếu bản ghi bình thường: {missing}")
    # huan luyen: khoi 0-2 cua moi muc tai; kiem dinh: khoi 3; kiem tra: khoi 4 cua muc tai do + ban ghi loi
    F_fit = np.vstack([_cwru_feats(str(normal[L]), b)[0] for L in LOADS for b in (0, 1, 2)])
    F_val = np.vstack([_cwru_feats(str(normal[L]), 3)[0] for L in LOADS])
    rpm = int(m[1])
    F_norm, names = _cwru_feats(str(normal[rpm]), 4)
    F_fault, _ = _cwru_feats(hits[0], None)
    F_fault = F_fault[: 2 * len(F_norm)]
    change_at = (len(F_norm) - 0.5) * cv.HOP_S + cv.WIN_S / 2
    res = _monitor(F_fit, F_val, np.vstack([F_norm, F_fault]), names, cv.HOP_S, cv.WIN_S, change_at=change_at)
    res.update(source="cwru", fault=fault, rpm=rpm, fault_type=m[2], diameter_mils=int(m[3]))
    return res

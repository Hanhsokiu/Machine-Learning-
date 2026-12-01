"""Phan D - doc du lieu phyphox / CWRU, chia cua so va trich dac trung rung.

Dac trung moi cua so, moi truc (x, y, z, |a|):
  - thoi gian: RMS, do lech chuan, dinh-dinh, do nhon (kurtosis), he so dinh (crest = peak/RMS),
    he so hinh dang (RMS / mean|x|)
  - tan so: nang luong theo n_bands dai tan deu tren [f_lo, fs/2] tu pho bien do FFT (cua so Hann),
    lay log1p; tan so dinh troi; trong tam pho (spectral centroid)
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import signal, stats


# ------------------------------------------------------------------ I/O
DELIMS = (",", ";", "\t")


def parse_phyphox_text(text):
    """Phan tich noi dung CSV xuat tu phyphox: cot 1 = thoi gian (s), cot 2-4 = gia toc x, y, z.

    Ho tro ca ba kieu xuat cua phyphox: "Comma, decimal point", "Semicolon, decimal comma"
    va "Tab separated". Bo dong hong/khong phai so, sap xep theo thoi gian, bo moc thoi gian trung.
    Tra ve t (N,), acc (N, 3).
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError("file CSV có ít hơn 2 dòng dữ liệu")
    delim = max(DELIMS, key=lines[0].count)
    decimal_comma = delim != ","
    data = []
    for r in csv.reader(lines[1:], delimiter=delim):
        if len(r) < 4:
            continue
        try:
            data.append([float(v.strip().replace(",", ".") if decimal_comma else v) for v in r[:4]])
        except ValueError:
            continue
    if len(data) < 2:
        raise ValueError("không đọc được dữ liệu số: cần ít nhất 4 cột (thời gian, x, y, z)")
    data = np.asarray(data, dtype=float)
    data = data[np.all(np.isfinite(data), axis=1)]
    data = data[np.argsort(data[:, 0], kind="stable")]
    data = data[np.r_[True, np.diff(data[:, 0]) > 0]]  # bo moc thoi gian trung
    if len(data) < 2:
        raise ValueError("cột thời gian không tăng")
    return data[:, 0], data[:, 1:4]


def load_phyphox_csv(path):
    """Doc file CSV cua phyphox (xem parse_phyphox_text)."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return parse_phyphox_text(text)


def extract_phyphox_zip(data, max_bytes=300_000_000):
    """phyphox xuat CSV duoi dang ZIP ('Raw Data.csv' + thu muc meta/). Tra ve (noi dung CSV, thiet bi).

    Thiet bi doc tu meta/device.csv neu co (de dien san cot 'phone' cua manifest).
    """
    import io
    import zipfile

    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members = [i for i in z.infolist() if not i.is_dir()]
        norm = lambda i: i.filename.replace("\\", "/").lower()  # noqa: E731
        csvs = [i for i in members if norm(i).endswith(".csv") and "meta/" not in norm(i)]
        if not csvs:
            raise ValueError("file ZIP không chứa CSV dữ liệu (hãy xuất phyphox dạng CSV)")
        pick = next((i for i in csvs if norm(i).endswith("raw data.csv")), csvs[0])
        if pick.file_size > max_bytes:
            raise ValueError("file CSV trong ZIP quá lớn")
        text = z.read(pick).decode("utf-8-sig", errors="replace")
        device = ""
        meta = next((i for i in members if norm(i).endswith("meta/device.csv") and i.file_size < 1_000_000), None)
        if meta is not None:
            lines = z.read(meta).decode("utf-8-sig", errors="replace").splitlines()
            if lines:
                d = max(DELIMS, key=lines[0].count)
                props = {r[0].strip(): r[1].strip() for r in csv.reader(lines, delimiter=d) if len(r) >= 2}
                device = " ".join(v for k in ("deviceBrand", "deviceModel") if (v := props.get(k)))
    return text, device


def phyphox_zip_meta(data):
    """Doc meta/ cua ZIP phyphox: thiet bi, thoi diem bat dau ghi (meta/time.csv) va so lan START.

    so lan START > 1 nghia la ban ghi bi tam dung roi ghi tiep (cot thoi gian co khoang ho).
    """
    import io
    import zipfile

    out = {"device": "", "start_unix": None, "start_text": "", "n_start": None}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        def read(suffix):
            i = next((i for i in z.infolist() if i.filename.replace("\\", "/").lower().endswith(suffix)
                      and i.file_size < 1_000_000), None)
            if i is None:
                return []
            lines = z.read(i).decode("utf-8-sig", errors="replace").splitlines()
            d = max(DELIMS, key=lines[0].count) if lines else ","
            return [[c.strip() for c in r] for r in csv.reader(lines, delimiter=d)]
        props = {r[0]: r[1] for r in read("meta/device.csv") if len(r) >= 2}
        out["device"] = " ".join(v for k in ("deviceBrand", "deviceModel") if (v := props.get(k)))
        out["phyphox_version"] = props.get("version", "")        # phien ban ung dung phyphox
        out["os_release"] = props.get("deviceRelease", "")       # phien ban he dieu hanh
        starts = [r for r in read("meta/time.csv")[1:] if r and r[0].upper().startswith("START")]
        if starts:
            out["n_start"] = len(starts)
            try:
                out["start_unix"] = float(starts[0][2])
            except (IndexError, ValueError):
                pass
            out["start_text"] = starts[0][3] if len(starts[0]) > 3 else ""
    return out


def load_phyphox_file(path):
    """Doc mot ban ghi phyphox: file .zip (giu nguyen ban xuat goc) hoac .csv. Tra ve (t, acc)."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        text, _ = extract_phyphox_zip(path.read_bytes())
        return parse_phyphox_text(text)
    return load_phyphox_csv(path)


def estimate_fs(t):
    """Tan so lay mau uoc luong = 1 / trung vi(dt)."""
    dt = np.diff(np.asarray(t, float))
    dt = dt[dt > 0]
    if dt.size == 0:
        raise ValueError("cột thời gian không tăng")
    return float(1.0 / np.median(dt))


def check_and_resample(t, acc, fs_target=None, max_jitter=0.2):
    """Dien thoai lay mau KHONG DEU. Uoc luong fs, bao cao do deu thoi gian, dua ve luoi deu.

    - Noi suy tuyen tinh ve luoi deu o tan so uoc luong fs_est.
    - Neu fs_target < fs_est: ha tan so bang resample_poly (CO loc chong chong pho). Noi suy thang
      xuong fs_target se lam thanh phan tren Nyquist moi gap nguoc thanh dinh gia.
    - Neu fs_target > fs_est: chi noi suy (khong them thong tin) va canh bao.
    Tra ve (acc_uniform, fs, report).
    """
    t = np.asarray(t, float)
    acc = np.asarray(acc, float)
    fs_est = estimate_fs(t)
    dt = np.diff(t)
    dt_med = 1.0 / fs_est
    report = {
        "fs_estimated": fs_est,
        "dt_cv": float(np.std(dt) / dt_med),
        "n_gaps": int(np.sum(dt > 5 * dt_med)),
        "duration_s": float(t[-1] - t[0]),
    }
    warnings = []
    if report["dt_cv"] > max_jitter:
        warnings.append("lấy mẫu rất không đều (kiểm tra chế độ tiết kiệm pin)")
    interp = lambda tu: np.column_stack([np.interp(tu, t, acc[:, j]) for j in range(acc.shape[1])])  # noqa: E731
    if fs_target is None or abs(fs_target - fs_est) <= 0.02 * fs_est:
        fs = fs_target or fs_est
        acc_u = interp(np.arange(t[0], t[-1], 1.0 / fs))
    elif fs_target < fs_est:
        acc_u = resample_poly_to(interp(np.arange(t[0], t[-1], 1.0 / fs_est)), fs_est, fs_target)
        fs = fs_target
    else:
        fs = fs_target
        acc_u = interp(np.arange(t[0], t[-1], 1.0 / fs))
        warnings.append(f"fs thực tế {fs_est:.0f} Hz thấp hơn fs yêu cầu {fs_target:.0f} Hz: dữ liệu bị nội suy lên")
    if warnings:
        report["warning"] = "; ".join(warnings)
    return acc_u, fs, report


def load_cwru_mat(path, channel="DE"):
    """Doc file .mat cua CWRU; bien co dang 'X097_DE_time'. Tra ve tin hieu 1 chieu va rpm."""
    from scipy.io import loadmat

    m = loadmat(path)
    key = next(k for k in m if k.endswith(f"_{channel}_time"))
    rpm_key = next((k for k in m if k.endswith("RPM")), None)
    rpm = float(np.ravel(m[rpm_key])[0]) if rpm_key else np.nan
    return np.ravel(m[key]).astype(np.float64), rpm


def resample_poly_to(x, fs_in, fs_out):
    """Ha tan so lay mau co loc chong rang cua (dung khi muon dua CWRU ve fs cua dien thoai)."""
    from fractions import Fraction

    fr = Fraction(fs_out / fs_in).limit_denominator(1000)
    return signal.resample_poly(x, fr.numerator, fr.denominator, axis=0)


# ------------------------------------------------------------------ cua so
def sliding_windows(x, win, hop):
    """x: (N,) hoac (N, C) -> (n_win, win, C)."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


# ------------------------------------------------------------------ dac trung
def window_features(W, fs, n_bands=16, f_lo=1.0, add_magnitude=True):
    """W: (n_win, win, C) -> (X (n_win, F), ten dac trung)."""
    if add_magnitude:
        W = np.concatenate([W, np.linalg.norm(W, axis=2, keepdims=True)], axis=2)
    W = W - W.mean(axis=1, keepdims=True)  # bo thanh phan DC / trong luc
    n_win, win, C = W.shape
    feats, names = [], []
    axes = ["x", "y", "z", "mag"][:C] if C <= 4 else [f"c{i}" for i in range(C)]

    rms = np.sqrt(np.mean(W**2, axis=1))
    peak = np.max(np.abs(W), axis=1)
    mean_abs = np.mean(np.abs(W), axis=1) + 1e-12
    for nm, val in [
        ("rms", rms),
        ("std", W.std(axis=1)),
        ("p2p", W.max(axis=1) - W.min(axis=1)),
        ("kurt", stats.kurtosis(W, axis=1, fisher=False)),
        ("crest", peak / (rms + 1e-12)),
        ("shape", rms / mean_abs),
    ]:
        feats.append(val)
        names += [f"{nm}_{a}" for a in axes]

    hann = np.hanning(win)[None, :, None]
    spec = np.abs(np.fft.rfft(W * hann, axis=1)) / win
    freqs = np.fft.rfftfreq(win, 1.0 / fs)
    edges = np.linspace(f_lo, fs / 2, n_bands + 1)
    for b in range(n_bands):
        m = (freqs >= edges[b]) & (freqs < edges[b + 1])
        feats.append(np.log1p(np.sum(spec[:, m, :] ** 2, axis=1) * 1e3))
        names += [f"band{b:02d}_{edges[b]:.0f}-{edges[b+1]:.0f}Hz_{a}" for a in axes]
    valid = freqs >= f_lo
    feats.append(freqs[valid][np.argmax(spec[:, valid, :], axis=1)])
    names += [f"fpeak_{a}" for a in axes]
    p = spec[:, valid, :] ** 2
    feats.append(np.sum(p * freqs[valid][None, :, None], axis=1) / (np.sum(p, axis=1) + 1e-12))
    names += [f"centroid_{a}" for a in axes]
    return np.concatenate(feats, axis=1), names


# ------------------------------------------------------------------ dac trung theo bac (order)
def estimate_rot_freq(W, fs, f_range=(8.0, 35.0), axes=(0, 1)):
    """Uoc luong tan so quay f_r moi cua so = dinh pho lon nhat trong f_range tren truc huong kinh.

    Dat f_range theo dai toc do that cua quat (vd. 900-1300 rpm -> 15-22 Hz). Neu co the,
    do rpm doc lap (ung dung tachometer / dem vach phan quang bang camera) de kiem tra.
    """
    win = W.shape[1]
    Wc = W - W.mean(axis=1, keepdims=True)
    nfft = 8 * win  # dem 0 de noi suy dinh min hon
    spec = np.abs(np.fft.rfft(Wc[:, :, list(axes)] * np.hanning(win)[None, :, None], n=nfft, axis=1)).sum(axis=2)
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    m = (freqs >= f_range[0]) & (freqs <= f_range[1])
    return freqs[m][np.argmax(spec[:, m], axis=1)]


def order_features(W, fs, orders=(0.5, 1, 1.5, 2, 3, 4, 5, 6), f_range=(8.0, 35.0), bw_order=0.15,
                   include_frot=False):
    """Bien do tuong doi tai cac bac k * f_r (chia cho RMS toan cua so) -> it phu thuoc toc do.

    Tra ve (X, names). include_frot=True them f_r lam dac trung - CHI nen bat khi moi toc do
    kiem tra deu da co trong tap huan luyen (f_r ngoai mien huan luyen tu no gay bao dong gia).
    """
    if W.shape[2] <= 3:
        W = np.concatenate([W, np.linalg.norm(W, axis=2, keepdims=True)], axis=2)
    W = W - W.mean(axis=1, keepdims=True)
    n_win, win, C = W.shape
    fr = estimate_rot_freq(W, fs, f_range)
    spec = np.abs(np.fft.rfft(W * np.hanning(win)[None, :, None], axis=1))
    freqs = np.fft.rfftfreq(win, 1.0 / fs)
    total = np.sqrt(np.sum(spec**2, axis=1)) + 1e-12
    feats, names = [], []
    for o in orders:
        amp = np.zeros((n_win, C))
        for i in range(n_win):
            f0 = o * fr[i]
            m = np.abs(freqs - f0) <= max(bw_order * fr[i], freqs[1])
            if f0 < fs / 2 and m.any():
                amp[i] = np.sqrt(np.sum(spec[i, m, :] ** 2, axis=0))
        feats.append(amp / total)
        names += [f"order{o}_{a}" for a in ["x", "y", "z", "mag"][:C]]
    # nang luong ngoai cac bac (dai rong, nhay voi co xat)
    harm = np.sum(np.stack(feats) ** 2, axis=0)
    feats.append(np.sqrt(np.clip(1 - harm, 0, None)))
    names += [f"nonharm_{a}" for a in ["x", "y", "z", "mag"][:C]]
    rms = np.sqrt(np.mean(W**2, axis=1))
    feats.append(stats.kurtosis(W, axis=1, fisher=False))
    names += [f"kurt_{a}" for a in ["x", "y", "z", "mag"][:C]]
    feats.append(np.max(np.abs(W), axis=1) / (rms + 1e-12))
    names += [f"crest_{a}" for a in ["x", "y", "z", "mag"][:C]]
    if include_frot:
        feats.append(fr[:, None])
        names += ["f_rot"]
    return np.concatenate(feats, axis=1), names

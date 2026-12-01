"""Quan ly du lieu dien thoai cho Phan D: manifest.csv, tai file len, kiem tra chat luong tung phien."""
from __future__ import annotations

import csv
import datetime as _dt
import os
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from experiments.d_pipeline import CONDITIONS, F_RANGE, check_design, read_manifest_rows
from lowrank.features import (check_and_resample, estimate_rot_freq, extract_phyphox_zip, load_phyphox_file,
                              parse_phyphox_text, phyphox_zip_meta, sliding_windows)

COLS = ["file", "session_id", "condition", "speed", "date", "phone", "notes"]
SPEEDS = (1, 2, 3)
TARGET_PER_SPEED = {"normal": 6, "imbalance": 3, "loose": 3, "rub": 3}   # kich ban toi thieu (Phu luc A)
MIN_FS, MIN_DURATION, MAX_DT_CV = 100.0, 60.0, 0.2
MAX_FILE = 300 * 1024 * 1024

# ten file kieu <trang thai>_muc<toc do>_<lan>.zip (vd. binhthuong_muc1_2.zip, coxat_muc3_1.zip,
# 1130_normal_v2_01.zip); trang thai viet tieng Viet khong dau hoac tieng Anh
COND_ALIASES = {
    "normal": ("normal", "binhthuong", "binh_thuong"),
    "imbalance": ("imbalance", "matcanbang", "mat_can_bang"),
    "loose": ("loose", "longchande", "long_chan_de", "longde"),
    "rub": ("rub", "coxat", "co_xat"),
}
NAME_RE = re.compile(r"^(?:\d+[_-])?(?P<cond>[a-z_]+?)[_-](?:muc|v|speed|tocdo)?(?P<speed>[123])(?:[_-](?P<rep>\d+))?$")


def parse_session_name(stem: str):
    """'binhthuong_muc1_2' -> ('normal', 1, 2); khong dung mau -> None."""
    m = NAME_RE.match(stem.strip().lower())
    if not m:
        return None
    cond = next((c for c, al in COND_ALIASES.items() if m["cond"].strip("_") in al), None)
    if cond is None:
        return None
    return cond, int(m["speed"]), (int(m["rep"]) if m["rep"] else None)


def quality_from_report(rep: dict) -> dict:
    """Danh gia chat luong mot ban ghi tu bao cao cua check_and_resample."""
    w = []
    if rep["fs_estimated"] < MIN_FS:
        w.append(f"fs thấp ({rep['fs_estimated']:.0f} Hz < {MIN_FS:.0f} Hz)")
    if rep["dt_cv"] > MAX_DT_CV:
        w.append("lấy mẫu không đều")
    if rep["n_gaps"]:
        w.append(f"{rep['n_gaps']} khoảng hở")
    if rep["duration_s"] < MIN_DURATION:
        w.append(f"ngắn ({rep['duration_s']:.0f} s < {MIN_DURATION:.0f} s)")
    return {"fs": round(rep["fs_estimated"], 1), "dt_cv": round(rep["dt_cv"], 3), "gaps": rep["n_gaps"],
            "duration": round(rep["duration_s"], 1), "warnings": w}


def _clean_field(s) -> str:
    s = re.sub(r"[\r\n\t]+", " ", str(s or "")).strip()[:300]
    return "'" + s if s[:1] in ("=", "+", "-", "@") else s   # tranh Excel hieu nham la cong thuc


class DataStore:
    def __init__(self, root):
        self.root = Path(root)
        self.raw = self.root / "data" / "raw"
        self.manifest = self.root / "data" / "manifest.csv"
        self.lock = threading.Lock()
        self._qcache: dict = {}

    # ------------------------------------------------------------ doc / ghi manifest
    def rows(self) -> list:
        if not self.manifest.exists():
            return []
        return [{c: r.get(c, "") for c in COLS} for r in read_manifest_rows(self.manifest)]

    def get(self, sid: str):
        return next((r for r in self.rows() if r["session_id"] == sid), None)

    def path_of(self, row: dict) -> Path:
        p = Path(row["file"])
        return p if p.is_absolute() else self.root / p

    def _write(self, rows: list) -> None:
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest.with_name("manifest.csv.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, self.manifest)

    def _next_id(self, rows: list) -> str:
        """Ma phien moi = lon nhat + 1, tinh ca cac phien da chuyen vao _trash: KHONG BAO GIO dung lai ma cu
        (tranh nham voi ket qua da chay truoc do)."""
        nums = [int(m.group(1)) for r in rows if (m := re.fullmatch(r"s(\d+)", r["session_id"].strip()))]
        trash = self.raw / "_trash"
        if trash.exists():
            nums += [int(m.group(1)) for p in trash.iterdir() if (m := re.search(r"_s(\d+)_", p.name))]
        return f"s{(max(nums) + 1 if nums else 1):03d}"

    # ------------------------------------------------------------ them / xoa phien
    def add(self, data: bytes, filename: str, condition: str, speed, date="", phone="", notes="") -> dict:
        if condition not in CONDITIONS:
            raise ValueError(f"trạng thái phải là một trong {list(CONDITIONS)}")
        try:
            speed = int(speed)
        except (TypeError, ValueError):
            raise ValueError("tốc độ phải là số 1, 2 hoặc 3") from None
        if speed not in SPEEDS:
            raise ValueError("tốc độ phải là 1, 2 hoặc 3")
        if not data:
            raise ValueError("file rỗng")
        name = (filename or "").lower()
        is_zip = name.endswith(".zip")
        if is_zip:
            text, device = extract_phyphox_zip(data)
            phone = phone or device
        elif name.endswith((".csv", ".txt")) or not name:
            text = data.decode("utf-8-sig", errors="replace")
        else:
            raise ValueError("chỉ nhận file .csv hoặc .zip xuất từ phyphox (không nhận Excel)")
        t, acc = parse_phyphox_text(text)          # bao loi ro rang neu file khong doc duoc
        _, _, rep = check_and_resample(t, acc)
        quality = quality_from_report(rep)
        with self.lock:
            rows = self.rows()
            sid = self._next_id(rows)
            # ZIP: giu nguyen ban xuat goc (co meta/ thiet bi, thoi diem ghi); CSV: luu noi dung CSV
            rel = f"data/raw/{sid}_{condition}_v{speed}." + ("zip" if is_zip else "csv")
            self.raw.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_bytes(data if is_zip else text.encode("utf-8"))
            note = _clean_field(notes)
            orig = Path(filename).name if filename else ""
            if orig:
                note = (note + " | " if note else "") + f"file gốc: {_clean_field(orig)}"
            row = {"file": rel, "session_id": sid, "condition": condition, "speed": str(speed),
                   "date": _clean_field(date), "phone": _clean_field(phone), "notes": note}
            rows.append(row)
            self._write(rows)
        return {**row, "quality": quality}

    def import_folder(self, folder) -> dict:
        """Nhap moi file .zip/.csv trong `folder` co ten dung mau (xem parse_session_name).

        File duoc sao NGUYEN BAN vao data/raw/ (giu ten goc); ma phien cap theo thu tu thoi diem ghi
        (doc tu meta/time.csv cua phyphox). File da co trong manifest (cung ten) duoc bo qua.
        """
        folder = Path(str(folder).strip().strip('"')).expanduser()
        if not folder.is_dir():
            raise ValueError(f"không tìm thấy thư mục: {folder}")
        rows = self.rows()
        known = {Path(r["file"]).name.lower() for r in rows}
        known |= {m.group(1).lower() for r in rows if (m := re.search(r"file gốc: ([^;|]+)", r["notes"]))}
        cands, skipped = [], []
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.suffix.lower() not in (".zip", ".csv"):
                continue
            parsed = parse_session_name(p.stem)
            if parsed is None:
                skipped.append({"file": p.name, "reason": "tên không theo mẫu <trạng thái>_muc<tốc độ>_<lần>"})
                continue
            if p.name.lower() in known:
                skipped.append({"file": p.name, "reason": "đã có trong manifest"})
                continue
            if p.stat().st_size > MAX_FILE:
                skipped.append({"file": p.name, "reason": "file quá lớn"})
                continue
            data = p.read_bytes()
            try:
                meta = phyphox_zip_meta(data) if p.suffix.lower() == ".zip" else {}
                text = (extract_phyphox_zip(data)[0] if p.suffix.lower() == ".zip"
                        else data.decode("utf-8-sig", errors="replace"))
                t, acc = parse_phyphox_text(text)
                quality = quality_from_report(check_and_resample(t, acc)[2])
            except Exception as e:  # noqa: BLE001
                skipped.append({"file": p.name, "reason": f"không đọc được: {str(e)[:120]}"})
                continue
            start = meta.get("start_unix") or p.stat().st_mtime
            cands.append((start, p, data, parsed, meta, quality))
        cands.sort(key=lambda c: c[0])
        added = []
        with self.lock:
            rows = self.rows()
            self.raw.mkdir(parents=True, exist_ok=True)
            for start, p, data, (cond, speed, rep_no), meta, quality in cands:
                sid = self._next_id(rows)
                dst = self.raw / p.name
                if dst.exists() and dst.read_bytes() != data:
                    dst = self.raw / f"{sid}_{p.name}"
                dst.write_bytes(data)
                when = (meta.get("start_text") or "")[:16] or _dt.datetime.fromtimestamp(start).strftime("%Y-%m-%d %H:%M")
                note = f"file gốc: {_clean_field(p.name)}" + (f"; lần {rep_no}" if rep_no else "")
                if meta.get("n_start") and meta["n_start"] > 1:
                    note += f"; {meta['n_start']} lần START (bị tạm dừng)"
                row = {"file": f"data/raw/{dst.name}", "session_id": sid, "condition": cond, "speed": str(speed),
                       "date": _clean_field(when), "phone": _clean_field(meta.get("device", "")), "notes": note}
                rows.append(row)
                added.append({**row, "quality": quality})
            if added:
                self._write(rows)
        return {"added": added, "skipped": skipped}

    def remove(self, sid: str) -> list:
        """Bo phien khoi manifest; file duoc CHUYEN vao data/raw/_trash (khong xoa han)."""
        with self.lock:
            rows = self.rows()
            gone = [r for r in rows if r["session_id"] == sid]
            if not gone:
                raise ValueError(f"không có phiên {sid}")
            trash = self.raw / "_trash"
            trash.mkdir(parents=True, exist_ok=True)
            moved = []
            for r in gone:
                p = self.path_of(r)
                if p.exists():
                    dst = trash / f"{time.strftime('%Y%m%d-%H%M%S')}_{p.name}"
                    shutil.move(str(p), str(dst))
                    moved.append(dst.name)
            self._write([r for r in rows if r["session_id"] != sid])
        return moved

    # ------------------------------------------------------------ chat luong / tong hop
    def quality(self, row: dict) -> dict:
        p = self.path_of(row)
        if not p.exists():
            return {"error": "không tìm thấy file"}
        st = p.stat()
        key = (str(p), st.st_mtime_ns, st.st_size)
        if key not in self._qcache:
            try:
                t, acc = load_phyphox_file(p)
                acc_u, fs, rep = check_and_resample(t, acc)
                q = quality_from_report(rep)
                x = acc_u - acc_u.mean(axis=0)
                if len(x) >= 2 * fs:
                    fr = estimate_rot_freq(sliding_windows(x, int(2 * fs), int(fs)), fs, F_RANGE)
                    q["f_rot"] = round(float(np.median(fr)), 2)
                    q["rms"] = round(float(np.sqrt(np.mean(np.sum(x ** 2, axis=1)))), 3)
                self._qcache[key] = q
            except Exception as e:  # noqa: BLE001
                self._qcache[key] = {"error": str(e)[:200]}
        return self._qcache[key]

    def summary(self) -> dict:
        rows = self.rows()
        items = [{**r, "quality": self.quality(r)} for r in rows]
        counts = {c: {str(s): 0 for s in SPEEDS} for c in CONDITIONS}
        for r in rows:
            if r["condition"] in counts and r["speed"] in counts[r["condition"]]:
                counts[r["condition"]][r["speed"]] += 1
        errs = check_design(rows) if rows else ["chưa có phiên nào"]
        n_bad = sum("error" in it["quality"] for it in items)
        n_warn = sum(bool(it["quality"].get("warnings")) for it in items)
        speeds = {r["speed"] for r in rows}
        full = all(counts[c][str(s)] >= TARGET_PER_SPEED[c] for c in CONDITIONS for s in SPEEDS)
        total_target = sum(TARGET_PER_SPEED.values()) * len(SPEEDS)
        checks = [
            {"label": "Đủ điều kiện chạy Phần D (≥ 5 phiên, ≥ 3 normal, ≥ 1 phiên lỗi)", "ok": not errs,
             "detail": "; ".join(errs)},
            {"label": "Có ít nhất 2 tốc độ (để đánh giá bỏ-một-tốc-độ)", "ok": len(speeds) >= 2,
             "detail": f"hiện có {len(speeds)} tốc độ"},
            {"label": "Mọi file đọc được", "ok": n_bad == 0, "detail": f"{n_bad} file lỗi" if n_bad else ""},
            {"label": "Không có cảnh báo chất lượng", "ok": n_warn == 0,
             "detail": f"{n_warn} phiên có cảnh báo" if n_warn else ""},
            {"label": f"Đủ kịch bản tối thiểu ({total_target} phiên, Phụ lục A)", "ok": full,
             "detail": f"{len(rows)}/{total_target} phiên"},
        ]
        return {"sessions": items, "counts": counts, "target": TARGET_PER_SPEED, "speeds": list(SPEEDS),
                "checks": checks, "ready": not errs and n_bad == 0,
                "manifest_mtime": self.manifest.stat().st_mtime if self.manifest.exists() else None}

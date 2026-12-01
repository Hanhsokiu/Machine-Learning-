"""Chay toan bo du an De tai 8 bang MOT lenh (Windows / macOS / Linux, khong can make).

    python run_all.py              # kiem thu + Phan C (bo qua C4 neu da co ket qua) + CWRU + Phan D + bao cao
    python run_all.py --test       # chi kiem thu nhanh (~5 s)
    python run_all.py --full       # chay lai ca C4 (~7 phut) va demo mo phong
    python run_all.py --download   # tu tai du lieu CWRU (~630 MB) neu chua co

Cuoi cung in bang tong ket DAT / LOI / BO QUA cho tung buoc.
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
PY = sys.executable
CWRU_DIR = ROOT / "data" / "external" / "CWRU_Bearing_NumPy"
MANIFEST = ROOT / "data" / "manifest.csv"
results: list[tuple[str, str, float, str]] = []


def run(name, cmd, cwd=ROOT, out_file=None):
    print(f"\n=== {name} ===\n$ {' '.join(map(str, cmd))}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=ENV, text=True, capture_output=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    log = p.stdout + p.stderr
    if out_file:
        Path(out_file).write_text(p.stdout, encoding="utf-8")
    tail = "\n".join(l for l in log.strip().splitlines() if "warning" not in l.lower())[-1500:]
    print(tail)
    ok = p.returncode == 0
    results.append((name, "DAT" if ok else "LOI", dt, "" if ok else f"ma loi {p.returncode}"))
    return ok


def skip(name, why):
    print(f"\n=== {name} ===\n[bo qua] {why}")
    results.append((name, "BO QUA", 0.0, why))


def check_env():
    print("=== Kiem tra moi truong ===")
    print("Python", sys.version.split()[0])
    missing = []
    for mod in ("numpy", "scipy", "sklearn", "matplotlib", "pytest"):
        try:
            m = importlib.import_module(mod)
            print(f"  {mod:11s} {getattr(m, '__version__', '')}")
        except ImportError:
            missing.append(mod)
    if sys.version_info < (3, 10):
        missing.append("python>=3.10")
    if missing:
        print(f"\nTHIEU: {missing}\nChay: {PY} -m pip install -r requirements.txt")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true", help="chi chay kiem thu")
    ap.add_argument("--full", action="store_true", help="chay lai C4 va demo mo phong")
    ap.add_argument("--download", action="store_true", help="tai du lieu CWRU neu chua co")
    ap.add_argument("--no-report", action="store_true", help="khong bien dich PDF")
    a = ap.parse_args()
    os.chdir(ROOT)
    (ROOT / "reports" / "results").mkdir(parents=True, exist_ok=True)
    check_env()

    # 1. Kiem thu Phan A
    run("1. Kiem thu tu dong (Phan A + du lieu/web)", [PY, "-m", "pytest", "-q", "tests"])
    if a.test:
        return summary()

    # 2. Phan C
    run("2a. C1-C2", [PY, "experiments/c1_c2_pca_basics.py"], out_file=ROOT / "reports/c1_c2_output.txt")
    run("2b. C3 Johnson-Lindenstrauss", [PY, "experiments/c3_johnson_lindenstrauss.py"],
        out_file=ROOT / "reports/c3_output.txt")
    if a.full or not (ROOT / "reports/c4_output.txt").exists():
        run("2c. C4 benchmark SVD (~7 phut)", [PY, "experiments/c4_svd_benchmark.py"],
            out_file=ROOT / "reports/c4_output.txt")
    else:
        skip("2c. C4 benchmark SVD", "da co reports/c4_output.txt (dung --full de chay lai)")

    # 3. CWRU
    if not (CWRU_DIR / "Data").exists() and a.download:
        if shutil.which("git"):
            run("3a. Tai du lieu CWRU", ["git", "clone", "--depth", "1",
                                          "https://github.com/srigas/CWRU_Bearing_NumPy.git", str(CWRU_DIR)])
        else:
            skip("3a. Tai du lieu CWRU", "chua cai git; tai ZIP tu github.com/srigas/CWRU_Bearing_NumPy")
    if (CWRU_DIR / "Data").exists():
        run("3b. Kiem dinh ngoai CWRU", [PY, "experiments/cwru_validation.py", "--data", str(CWRU_DIR / "Data"),
                                         "--out", "reports/results/cwru.json"])
    else:
        skip("3b. Kiem dinh ngoai CWRU", "chua co du lieu (them --download); dung ket qua cwru.json san co")

    # 4. Phan D
    if a.full:
        for feat in ("bands", "orders"):
            run(f"4a. Demo mo phong ({feat})", [PY, "experiments/d_pipeline.py", "--synthetic", "--features", feat,
                                                "--out", f"reports/results/demo_{feat}.json"])
    if MANIFEST.exists():
        for feat in ("bands", "orders"):
            run(f"4b. Phan D du lieu dien thoai ({feat})",
                [PY, "experiments/d_pipeline.py", "--manifest", str(MANIFEST), "--features", feat,
                 "--out", f"reports/results/phone_{feat}.json"])
    else:
        skip("4b. Phan D du lieu dien thoai", "chua co data/manifest.csv (xem Phu luc A)")

    # 5. Hinh, bang, bao cao
    run("5a. Sinh hinh", [PY, "experiments/make_figures.py"])
    run("5b. Sinh bang LaTeX", [PY, "experiments/make_tables.py"])
    if a.no_report:
        skip("5c. Bien dich PDF", "--no-report")
    elif shutil.which("latexmk"):
        ok = run("5c. Bien dich PDF", ["latexmk", "-g", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                 cwd=ROOT / "reports/latex")
        if ok:
            print("PDF:", ROOT / "reports/latex/main.pdf")
    else:
        skip("5c. Bien dich PDF", "chua cai TeX Live/MiKTeX; tai reports/latex + reports/figures len Overleaf (XeLaTeX)")
    return summary()


def summary():
    print("\n" + "=" * 72 + "\nTONG KET")
    for name, st, dt, note in results:
        print(f"  [{st:6s}] {name:45s} {dt:6.1f}s  {note}")
    n_err = sum(st == "LOI" for _, st, _, _ in results)
    print("=" * 72)
    print("TAT CA DAT" if n_err == 0 else f"{n_err} BUOC LOI - xem log o tren")
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()

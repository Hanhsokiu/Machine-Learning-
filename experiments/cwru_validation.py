"""Kiem dinh ngoai tren du lieu that CWRU (Case Western Reserve University Bearing Data Center).

Du lieu: ban .npz cua github.com/srigas/CWRU_Bearing_NumPy (tai bang scripts/get_cwru.sh).
Kenh DE (gia toc ke dau truyen dong). Dung CUNG tan so lay mau 48 kHz cho ca ban ghi binh thuong
va ban ghi loi (*_DE48): ban ghi Normal dai ~485 000 mau ~ 10 s o 48 kHz, cung do dai thoi gian
voi ban ghi loi DE12 (~122 000 mau o 12 kHz) -> Normal duoc ghi o 48 kHz.

Giao thuc (chong ro ri):
  * Moi ban ghi binh thuong (4 muc tai 0-3 hp) duoc cat thanh 5 KHOI THOI GIAN lien tiep TRUOC khi
    chia cua so -> khong cua so nao vat qua hai khoi.
  * Gap j: khoi j = kiem tra, khoi (j+1) mod 5 = kiem dinh (dat nguong), 3 khoi con lai = huan luyen.
  * Ban ghi loi khong bao gio dung de huan luyen hay dat nguong; k chon theo quy tac 90 % phuong sai.
  * Bo-mot-tai: huan luyen tren binh thuong cua 3 muc tai, kiem tra tren muc tai thu 4.
  * Ha tan so lay mau: 48 kHz -> 12 kHz -> 1 kHz -> 200 Hz (co loc chong rang cua) de do luong thong tin
    mat di khi dung cam bien dien thoai.
Chay: python experiments/cwru_validation.py --data /duong/dan/CWRU_Bearing_NumPy/Data
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lowrank.features import resample_poly_to, sliding_windows, window_features  # noqa: E402
from experiments.d_pipeline import Detector, METHODS  # noqa: E402

FS0 = 48_000
WIN_S, HOP_S = 0.25, 0.125
N_BLOCKS = 5
N_BANDS = 16
LOADS = {1797: 0, 1772: 1, 1750: 2, 1730: 3}
NAME_RE = re.compile(r"(\d{4})_(IR|B|OR@\d+)_(\d+)_DE48")


def load_all(data_dir):
    normal, faults = {}, []
    for f in sorted(glob.glob(str(Path(data_dir) / "*" / "*.npz"))):
        name = Path(f).stem
        z = np.load(f)
        if name.endswith("_Normal"):
            normal[int(name[:4])] = z["DE"].ravel().astype(float)
            continue
        m = NAME_RE.fullmatch(name)
        if m and "DE" in z.files:
            rpm, ftype, diam = int(m[1]), m[2], int(m[3])
            faults.append(dict(rpm=rpm, type=ftype.split("@")[0], subtype=ftype, diam=diam,
                               x=z["DE"].ravel().astype(float), name=name))
    return normal, faults


def feats(x, fs):
    win, hop = int(WIN_S * fs), int(HOP_S * fs)
    W = sliding_windows(x, win, hop)
    F, names = window_features(W, fs, n_bands=N_BANDS, f_lo=max(1.0, fs / 2000), add_magnitude=False)
    return F, names


def prepare(normal, faults, fs):
    """Ha tan so (neu can) roi tinh dac trung cho tung khoi / tung ban ghi loi."""
    rs = (lambda x: x) if fs == FS0 else (lambda x: resample_poly_to(x, FS0, fs))
    blocks = {}
    for rpm, x in normal.items():
        x = rs(x)
        edges = np.linspace(0, len(x), N_BLOCKS + 1).astype(int)
        blocks[rpm] = [feats(x[edges[b]:edges[b + 1]], fs)[0] for b in range(N_BLOCKS)]
    F_fault = [dict(f, F=feats(rs(f["x"]), fs)[0]) for f in faults]
    return blocks, F_fault


def run_split(blocks, F_fault, fold, seed, train_loads, test_loads, methods, recal=False):
    """recal=True: nguong dat tren khoi kiem dinh (~2 s) cua CHINH muc tai kiem tra (hieu chinh lai
    nguong o dieu kien moi); mo hinh van chi huan luyen tren cac muc tai khac."""
    val_b = (fold + 1) % N_BLOCKS
    tr = np.vstack([blocks[r][b] for r in train_loads for b in range(N_BLOCKS) if b not in (fold, val_b)])
    va = np.vstack([blocks[r][val_b] for r in (test_loads if recal else train_loads)])
    te_n = np.vstack([blocks[r][fold] for r in test_loads])
    te_f = [f for f in F_fault if f["rpm"] in test_loads]
    out = {}
    for mth in methods:
        det = Detector(mth, seed).fit(tr)
        thr = np.quantile(det.score(va), 0.99)
        s_n = det.score(te_n)
        s_f = [det.score(f["F"]) for f in te_f]
        s_f_all = np.concatenate(s_f)
        y = np.r_[np.zeros(len(s_n)), np.ones(len(s_f_all))]
        r = dict(auc=roc_auc_score(y, np.r_[s_n, s_f_all]), far=float(np.mean(s_n > thr)),
                 dr=float(np.mean(s_f_all > thr)))
        for key in ("type", "diam"):
            for v in sorted({f[key] for f in te_f}):
                sel = np.concatenate([s for s, f in zip(s_f, te_f) if f[key] == v])
                r[f"dr_{key}_{v}"] = float(np.mean(sel > thr))
        out[mth] = r
    return out


def aggregate(runs):
    keys = sorted({k for r in runs for m in r for k in r[m]})
    return {m: {k: [float(np.mean([r[m][k] for r in runs if k in r[m]])),
                    float(np.std([r[m][k] for r in runs if k in r[m]]))] for k in keys}
            for m in runs[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/external/CWRU_Bearing_NumPy/Data")
    ap.add_argument("--out", default="reports/results/cwru.json")
    a = ap.parse_args()
    normal, faults = load_all(a.data)
    print(f"Ban ghi binh thuong: {sorted(normal)} ; ban ghi loi DE48: {len(faults)}")
    loads = sorted(normal)
    res = {"meta": {"n_fault_files": len(faults),
                    "fault_files": sorted(f["name"] for f in faults),
                    "normal_lengths_s": {str(k): len(v) / FS0 for k, v in normal.items()},
                    "win_s": WIN_S, "hop_s": HOP_S, "n_blocks": N_BLOCKS}}
    for fs in (48_000, 12_000, 1_000, 200):
        blocks, F_fault = prepare(normal, faults, fs)
        n_tr = sum(len(b) for b in blocks[loads[0]])
        print(f"\n### fs = {fs} Hz  ({F_fault[0]['F'].shape[1]} dac trung, ~{n_tr} cua so binh thuong/muc tai)")
        methods = METHODS if fs in (48_000, 200) else ["pca_t2", "pca_spe", "pca_comb"]
        runs = [run_split(blocks, F_fault, j, j, loads, loads, methods) for j in range(N_BLOCKS)]
        agg = aggregate(runs)
        res[f"fs{fs}_blocks"] = agg
        for m, r in agg.items():
            print(f"  {m:9s} AUC {r['auc'][0]:.3f}+/-{r['auc'][1]:.3f}  DR {r['dr'][0]:.3f}  FAR {r['far'][0]:.3f}"
                  f"  IR {r.get('dr_type_IR',[np.nan])[0]:.2f} B {r.get('dr_type_B',[np.nan])[0]:.2f}"
                  f" OR {r.get('dr_type_OR',[np.nan])[0]:.2f}")
        if fs == 48_000:
            lolo = {}
            for held in loads:
                tr_l = [r for r in loads if r != held]
                runs = [run_split(blocks, F_fault, j, j, tr_l, [held], METHODS) for j in range(N_BLOCKS)]
                lolo[str(held)] = aggregate(runs)
            res["fs48000_leave_one_load_out"] = lolo
            lolo_r = {}
            for held in loads:
                tr_l = [r for r in loads if r != held]
                runs = [run_split(blocks, F_fault, j, j, tr_l, [held], METHODS, recal=True) for j in range(N_BLOCKS)]
                lolo_r[str(held)] = aggregate(runs)
            res["fs48000_leave_one_load_out_recal"] = lolo_r
            print("  Bo-mot-tai + hieu chinh nguong (AUC / FAR / DR pca_comb):",
                  {k: (round(v["pca_comb"]["auc"][0], 3), round(v["pca_comb"]["far"][0], 3), round(v["pca_comb"]["dr"][0], 3)) for k, v in lolo_r.items()})
            print("  Bo-mot-tai (AUC / FAR cua pca_comb):",
                  {k: (round(v["pca_comb"]["auc"][0], 3), round(v["pca_comb"]["far"][0], 3)) for k, v in lolo.items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"\nda luu {a.out}")


if __name__ == "__main__":
    main()

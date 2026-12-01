"""Sinh cac bang LaTeX cho bao cao tu reports/results/*.json -> reports/latex/generated/*.tex

Moi so trong bao cao deu den tu file ket qua; khong go tay so lieu.
Thieu file ket qua nao thi bang tuong ung duoc thay bang khung canh bao (khong lam hong ca bao cao).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "reports" / "results"
GEN = ROOT / "reports" / "latex" / "generated"
GEN.mkdir(parents=True, exist_ok=True)

NAMES = {"pca_t2": "PCA $T^2$", "pca_spe": "PCA SPE", "pca_comb": "PCA $T^2$+SPE",
         "kpca": "PCA hàm nhân", "ae": "Tự mã hóa MLP", "ocsvm": "SVM một lớp", "iforest": "Rừng cô lập"}


def missing(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def num(x, d=3):
    return "--" if missing(x) else f"{x:.{d}f}".replace(".", "{,}")


def pm(v, d=3):
    return "--" if v is None or missing(v[0]) else f"${num(v[0], d)} \\pm {num(v[1], d)}$"


def pct(v, d=1):
    return "--" if v is None or missing(v[0]) else f"${num(100 * v[0], d)} \\pm {num(100 * v[1], d)}$"


def sci(x):
    if missing(x):
        return "[?]"
    m, e = f"{x:.1e}".split("e")
    return f"${m.replace('.', '{,}')}\\times 10^{{{int(e)}}}$"


def write(name, body):
    (GEN / f"{name}.tex").write_text(body, encoding="utf-8")


def box(msg):
    return (r"\begin{center}\fcolorbox{red}{red!5}{\parbox{0.9\linewidth}{\centering " + msg + r"}}\end{center}")


def load(name):
    f = RES / f"{name}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def table(spec, header, rows):
    return ("\\begin{tabular}{" + spec + "}\n\\toprule\n" + header + "\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}")


def det_table(agg, cols):
    methods = [m for m in NAMES if m in (agg or {})]
    if not methods:
        return box(r"\textbf{Chưa có kết quả} cho thiết lập này.")
    rows = [NAMES[m] + " & " + " & ".join(c[2](agg[m].get(c[0])) for c in cols) + r" \\" for m in methods]
    tab = table("l" + "c" * len(cols), "Phương pháp & " + " & ".join(c[1] for c in cols) + r" \\", rows)
    return tab if len(cols) <= 5 else r"\resizebox{\linewidth}{!}{" + tab + "}"


fd = load("figures_data") or {}
NO_FIG = box(r"\textbf{Chưa có kết quả.} Chạy \texttt{python experiments/make\_figures.py}.")

# ---------------- A2 IPCA
d = fd.get("a2_ipca_rel_diff")
write("a2_ipca", "; ".join(f"cỡ lô {k}: {sci(v)}" for k, v in d.items()) if d else "[chưa có kết quả]")

# ---------------- A4 FAR
if fd.get("a4_far"):
    rows = [f"{n} & {num(float(a), 2)} & " + " & ".join(pct(r[k], 2) for k in ("chi2", "F", "jm", "box")) + r" \\"
            for n, by_a in fd["a4_far"].items() for a, r in by_a.items()]
    write("a4_far", table("rrcccc", r"$n$ huấn luyện & $\alpha$ & $T^2$, giới hạn $\chi^2_k$ & $T^2$, giới hạn $F$ & "
                          r"SPE, Jackson--Mudholkar & SPE, Box \\", rows))
else:
    write("a4_far", NO_FIG)

# ---------------- C3
if fd.get("c3"):
    from scipy.stats import chi2
    EPS_JL = 0.2  # cung gia tri voi make_figures.py (C3)

    def frac(v, d=2):
        return f"{num(100 * v, d)}\\,\\%"

    def bound(v):  # can Chernoff cua B4 cho mot cap; > 1 la vo nghia
        if v >= 1:
            return r"$>100\,\%$"
        return frac(v, 1) if v >= 1e-3 else sci(100 * v) + r"\,\%"

    rows = []
    for r in fd["c3"]["rows"]:
        k = r["k"]
        p_exact = chi2.sf((1 + EPS_JL) * k, k) + chi2.cdf((1 - EPS_JL) * k, k)  # ty so meo ~ chi2_k / k (B4, buoc 1)
        b4 = 2 * math.exp(-k / 2 * (EPS_JL ** 2 / 2 - EPS_JL ** 3 / 3))          # B4, buoc 2-3
        rows.append(f"{k} & {num(r['mean'])} & {num(r['sd'])} & {num(r['sd_theory'])} & "
                    f"[{num(r['min'], 2)}; {num(r['max'], 2)}] & {frac(r['frac_out'])} & {frac(p_exact)} & {bound(b4)} \\\\")
    header = (r"& & & & & \multicolumn{3}{c}{tỷ lệ cặp lệch $>\varepsilon$} \\ \cmidrule(lr){6-8}" "\n"
              r"$k$ & trung bình & độ lệch chuẩn & $\sqrt{2/k}$ & [min; max] & thực nghiệm & lý thuyết $\chi^2_k$ & cận B4 \\")
    write("c3_jl", table("rccccccc", header, rows))
else:
    write("c3_jl", NO_FIG)

# ---------------- C4
lab = {"SVD day du": "SVD đầy đủ", "rSVD q=0": "rSVD, $q=0$", "rSVD q=1": "rSVD, $q=1$", "rSVD q=2": "rSVD, $q=2$",
       "lap luy thua": "Lặp lũy thừa + giảm bậc"}
c4 = fd.get("c4") or {}
if c4.get("nhanh") and c4.get("cham"):
    rows = []
    for m in lab:
        a, b = c4["nhanh"].get(m), c4["cham"].get(m)
        if a and b:
            rows.append(f"{lab[m]} & ${num(a[0], 2)} \\pm {num(a[1], 2)}$ & ${num(a[2], 4)} \\pm {num(a[3], 4)}$ & "
                        f"${num(b[0], 2)} \\pm {num(b[1], 2)}$ & ${num(b[2], 4)} \\pm {num(b[3], 4)}$ \\\\")
    write("c4_svd", table("lcccc", r"& \multicolumn{2}{c}{Phổ suy giảm nhanh, $\sigma_i=0{,}8^{\,i-1}$} & "
                          r"\multicolumn{2}{c}{Phổ suy giảm chậm, $\sigma_i=i^{-1/2}$} \\" "\n"
                          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
                          r"Phương pháp & thời gian (s) & $\|A-\hat A_k\|_2/\sigma_{k+1}$ & thời gian (s) & "
                          r"$\|A-\hat A_k\|_2/\sigma_{k+1}$ \\", rows))
else:
    write("c4_svd", box(r"\textbf{Chưa có kết quả C4.} Chạy \texttt{python experiments/c4\_svd\_benchmark.py}."))

# ---------------- CWRU
cw = load("cwru")
cols = [("auc", "AUC", pm), ("dr", "Phát hiện (\\%)", pct), ("far", "Báo động giả (\\%)", pct),
        ("dr_type_IR", "Vòng trong", pct), ("dr_type_B", "Bi", pct), ("dr_type_OR", "Vòng ngoài", pct)]
if cw:
    write("cwru_48k", det_table(cw.get("fs48000_blocks"), cols))
    write("cwru_200", det_table(cw.get("fs200_blocks"), cols))
    rows = []
    for fs in (48000, 12000, 1000, 200):
        r = (cw.get(f"fs{fs}_blocks") or {}).get("pca_comb")
        if r:
            rows.append(f"{fs:,}".replace(",", "\\,") + f" & {pm(r.get('auc'))} & {pct(r.get('dr'))} & {pct(r.get('far'))} & "
                        + " & ".join(pct(r.get(f"dr_diam_{d}")) for d in (7, 14, 21)) + r" \\")
    write("cwru_fs", table("rcccccc", r"$f_s$ (Hz) & AUC & Phát hiện (\%) & Báo động giả (\%) & 0{,}007$''$ & "
                           r"0{,}014$''$ & 0{,}021$''$ \\", rows))
    loadname = {"1797": "0 hp (1797)", "1772": "1 hp (1772)", "1750": "2 hp (1750)", "1730": "3 hp (1730)"}
    lolo, recal = cw.get("fs48000_leave_one_load_out") or {}, cw.get("fs48000_leave_one_load_out_recal") or {}
    rows = []
    for held in loadname:
        a, b = (lolo.get(held) or {}).get("pca_comb"), (recal.get(held) or {}).get("pca_comb")
        if a:
            rows.append(f"{loadname[held]} & {pm(a.get('auc'))} & {pct(a.get('far'))} & {pct(a.get('dr'))} & "
                        f"{pct((b or {}).get('far'))} & {pct((b or {}).get('dr'))} \\\\")
    write("cwru_lolo", table("lccccc", r"& & \multicolumn{2}{c}{Ngưỡng từ các mức tải khác} & "
                             r"\multicolumn{2}{c}{Ngưỡng hiệu chỉnh lại ($\approx$2\,s)} \\" "\n"
                             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}" "\n"
                             r"Mức tải kiểm tra & AUC & Báo động giả & Phát hiện & Báo động giả & Phát hiện \\", rows))
    m = cw.get("meta", {})
    write("cwru_meta", f"{m.get('n_fault_files', '?')} bản ghi lỗi DE48, {len(m.get('normal_lengths_s', {}))} bản ghi "
          "bình thường dài " + ", ".join(f"{num(v, 1)}\\,s" for v in m.get("normal_lengths_s", {}).values()))
else:
    msg = box(r"\textbf{Chưa có kết quả CWRU.} Tải dữ liệu (\texttt{scripts/get\_cwru.sh}) rồi chạy "
              r"\texttt{python experiments/cwru\_validation.py}.")
    for name in ("cwru_48k", "cwru_200", "cwru_fs", "cwru_lolo"):
        write(name, msg)
    write("cwru_meta", r"\textcolor{red}{[chưa có]}")

# ---------------- dien thoai (that) va mo phong
NAMES_B = {**NAMES, "frot_knn": r"\textit{Chỉ $f_r$ (đối chứng)}"}
cols_d = [("auc", "AUC", pm), ("dr", "Phát hiện", pct), ("far", "Báo giả", pct),
          ("far_session", "Phiên BT bị báo", pct), ("dr_imbalance", "Mất c.bằng", pct), ("dr_loose", "Lỏng chân", pct),
          ("dr_rub", "Cọ xát", pct), ("dr_matched", "Lỗi cùng $f_r$", pct)]


def det_table_b(agg, cols):
    """Nhu det_table nhung them dong doi chung 'chi f_r' (ngan bang duong ke)."""
    agg = agg or {}
    methods = [m for m in NAMES if m in agg]
    if not methods:
        return box(r"\textbf{Chưa có kết quả} cho thiết lập này.")
    rows = [NAMES_B[m] + " & " + " & ".join(c[2](agg[m].get(c[0])) for c in cols) + r" \\" for m in methods]
    if "frot_knn" in agg:
        rows += [r"\midrule", NAMES_B["frot_knn"] + " & " + " & ".join(c[2](agg["frot_knn"].get(c[0])) for c in cols) + r" \\"]
    tab = table("l" + "c" * len(cols), "Phương pháp & " + " & ".join(c[1] for c in cols) + r" \\", rows)
    return r"\resizebox{\linewidth}{!}{" + tab + "}"


def speed_table(results):
    """Bo-mot-toc-do: nguong tu toc do cu va nguong hieu chinh lai tren 1 phien binh thuong cua toc do moi."""
    rows = []
    for label, r in results:
        if not r or not r.get("speed"):
            continue
        rows.append(r"\multicolumn{8}{l}{\textit{" + label + r"}} \\")
        for m in list(NAMES) + ["frot_knn"]:
            a, b = r["speed"].get(m), (r.get("speed_recal") or {}).get(m)
            if a:
                rows.append(f"{NAMES_B[m]} & {pm(a.get('auc'))} & {pct(a.get('far'))} & {pct(a.get('far_session'))} & "
                            f"{pct(a.get('dr'))} & {pct((b or {}).get('far'))} & {pct((b or {}).get('far_session'))} & "
                            f"{pct((b or {}).get('dr'))} \\\\")
    if not rows:
        return box(r"Không đánh giá bỏ-một-tốc-độ: dữ liệu chưa có ít nhất 2 tốc độ.")
    tab = table("lccccccc", r"& & \multicolumn{3}{c}{Ngưỡng từ các tốc độ khác} & "
                r"\multicolumn{3}{c}{Ngưỡng hiệu chỉnh lại (1 phiên BT)} \\" "\n"
                r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n"
                r"Phương pháp & AUC & Báo giả & Phiên BT bị báo & Phát hiện & Báo giả & Phiên BT bị báo & Phát hiện \\",
                rows)
    return r"\resizebox{\linewidth}{!}{" + tab + "}"


PH_MISSING = box(r"\textbf{CHƯA CÓ DỮ LIỆU THẬT.} Thu dữ liệu theo Phụ lục~\ref{app:thu-du-lieu}, nhập bằng "
                 r"\texttt{python scripts/import\_phyphox.py <thư mục>} rồi chạy \texttt{make partD \&\& make report}.")
for prefix in ("phone", "demo"):
    res_p = {}
    for feat in ("bands", "orders"):
        key = f"{prefix}_{feat}"
        r = res_p[feat] = load(key)
        if r:
            write(f"{key}_session", det_table_b(r.get("session"), cols_d))
            meta = r.get("meta", {})
            fs = meta.get("fs")
            write(f"{key}_meta", f"{meta.get('n_sessions', '?')} phiên, {meta.get('n_windows', '?')} cửa sổ, "
                  f"{meta.get('n_features', '?')} đặc trưng" + (f", $f_s$ chung {fs:.0f}\\,Hz" if fs else ""))
        else:
            write(f"{key}_session", PH_MISSING if prefix == "phone" else box("Chưa chạy demo mô phỏng."))
            write(f"{key}_meta", r"\textcolor{red}{[chưa có]}")
    write(f"{prefix}_speed", speed_table([("Đặc trưng dải tần", res_p["bands"]), ("Đặc trưng theo bậc", res_p["orders"])])
          if (res_p["bands"] or res_p["orders"]) else PH_MISSING)

# ---------------- mo ta du lieu dien thoai (tu phone_figures.json)
pf = load("phone_figures")
VN = {"normal": "Bình thường", "imbalance": "Mất cân bằng", "loose": "Lỏng chân đế", "rub": "Cọ xát"}
ph_macros = {}
if pf:
    rows = []
    for c in VN:
        for v in (1, 2, 3):
            g = pf["by_cond_speed"].get(f"{c}|{v}")
            if g:
                rows.append(f"{VN[c] if v == 1 else ''} & {v} & {g['n']} & {num(g['fr_med'], 2)} "
                            f"[{num(g['fr_min'], 2)}; {num(g['fr_max'], 2)}] & {num(g['rms_med'], 2)} "
                            f"[{num(g['rms_min'], 2)}; {num(g['rms_max'], 2)}] \\\\")
        rows.append(r"\midrule")
    write("phone_data", table("lcccc", r"Trạng thái & Mức & Số phiên & $f_r$ (Hz): trung vị [min; max] & "
                              r"RMS (m/s²): trung vị [min; max] \\", rows[:-1]))
    m = pf.get("matched", {})
    td = pf.get("threshold_diag", {})
    mon = pf.get("monitor", {})
    seg = mon.get("segments", {})
    ph_macros = {
        "PhN": str(pf["n_sessions"]), "PhMin": num(pf["total_minutes"], 0), "PhFs": num(pf["fs"][0], 0),
        "PhDurMin": num(pf["duration_range"][0], 0), "PhDurMax": num(pf["duration_range"][1], 0),
        "PhDtCv": sci(pf["dt_cv_max"]), "PhGaps": str(pf["gaps_total"]),
        "PhDevice": (pf.get("devices") or ["?"])[0].replace(",", "{,}"),
        "PhPhyphox": (pf.get("phyphox_versions") or ["?"])[0], "PhOS": (pf.get("os_releases") or ["?"])[0],
        "PhNoise": num(pf.get("noise_rms"), 4) if pf.get("noise_rms") else "?",
        "PhNoiseDur": num(pf.get("noise_duration"), 0) if pf.get("noise_duration") else "?",
        "PhNoiseRatio": num(float(__import__("numpy").median([x["rms"] for x in pf["sessions"] if x["cond"] == "normal"]))
                            / pf["noise_rms"], 0) if pf.get("noise_rms") else "?",
        "PhImbRatio": num(m.get("imbalance", {}).get("rms_ratio"), 1),
        "PhRubRatio": num(m.get("rub", {}).get("rms_ratio"), 1),
        "PhLooseRatio": num(m.get("loose", {}).get("rms_ratio"), 2),
        "PhMatchedHz": num(m.get("normal", {}).get("fr_med"), 2),
        "PhThrSOne": num(td.get("s001", {}).get("ratio"), 0), "PhThrSOneN": str(td.get("s001", {}).get("n_in", "?")),
        "PhThrSFourteen": num(td.get("s014", {}).get("ratio"), 0),
        "PhThrSFourteenN": str(td.get("s014", {}).get("n_in", "?")),
        "PhBadN": str(td.get("bad_folds", {}).get("n", "?")), "PhFoldsN": str(td.get("bad_folds", {}).get("n_total", "?")),
        "PhBadDrMed": num(100 * td.get("bad_folds", {}).get("dr_med", float("nan")), 0),
        "PhBadDrMax": num(100 * td.get("bad_folds", {}).get("dr_max", float("nan")), 0),
        "PhBadLow": str(td.get("bad_folds", {}).get("n_below_10", "?")),
        "PhOkDrMed": num(100 * td.get("bad_folds", {}).get("dr_med_others", float("nan")), 0),
        "PhMonK": str(mon.get("k", "?")), "PhMonVal": ", ".join(mon.get("val", [])),
        "PhMonNormFrac": num(100 * seg.get("s025", {}).get("frac_t2", float("nan")), 1),
        "PhMonImbT": num(seg.get("s032", {}).get("median_t2_ratio"), 0),
        "PhMonRubT": num(seg.get("s041", {}).get("median_t2_ratio"), 1),
        "PhMonRubSpe": num(seg.get("s041", {}).get("median_spe_ratio"), 1),
        "PhMonLooseFrac": num(100 * seg.get("s021", {}).get("frac_t2", float("nan")), 1),
    }
    # so lieu ket qua dung trong van ban (dac trung dai tan, chia theo phien)
    rb = load("phone_bands") or {}
    ro = load("phone_orders") or {}
    def g(r, split, m, k, scale=1, d=3):
        v = ((r.get(split) or {}).get(m) or {}).get(k)
        return num(scale * v[0], d) if v and not missing(v[0]) else "?"
    meths = [m for m in NAMES if m in (rb.get("session") or {})]
    if meths:
        aucs = [rb["session"][m]["auc"][0] for m in meths]
        fars = [rb["session"][m]["far"][0] for m in meths]
        fss = [rb["session"][m]["far_session"][0] for m in meths]
        ph_macros.update({
            "PhAucMin": num(min(aucs), 3), "PhAucMax": num(max(aucs), 3),
            "PhFarMin": num(100 * min(fars), 0), "PhFarMax": num(100 * max(fars), 0),
            "PhFsMin": num(100 * min(fss), 0), "PhFsMax": num(100 * max(fss), 0),
            "PhAucFr": g(rb, "session", "frot_knn", "auc", d=2),
            "PhMatchedComb": g(rb, "session", "pca_comb", "dr_matched", 100, 0),
            "PhMatchedFr": g(rb, "session", "frot_knn", "dr_matched", 100, 0),
            "PhImbIf": g(rb, "session", "iforest", "dr_imbalance", 100, 0),
            "PhImbT": g(rb, "session", "pca_t2", "dr_imbalance", 100, 0),
            "PhAucOrdMin": num(min(ro["session"][m]["auc"][0] for m in meths), 3) if ro.get("session") else "?",
            "PhAucOrdMax": num(max(ro["session"][m]["auc"][0] for m in meths), 3) if ro.get("session") else "?",
            "PhSpFarB": g(rb, "speed", "pca_comb", "far", 100, 0), "PhSpFarBR": g(rb, "speed_recal", "pca_comb", "far", 100, 0),
            "PhSpFarO": g(ro, "speed", "pca_comb", "far", 100, 0), "PhSpFarOR": g(ro, "speed_recal", "pca_comb", "far", 100, 0),
            "PhSpDrB": g(rb, "speed", "pca_comb", "dr", 100, 0), "PhSpDrBR": g(rb, "speed_recal", "pca_comb", "dr", 100, 0),
        })
else:
    write("phone_data", PH_MISSING)
# macro co gia tri mac dinh de bao cao van bien dich khi chua co du lieu
PH_KEYS = ["PhN", "PhMin", "PhFs", "PhDurMin", "PhDurMax", "PhDtCv", "PhGaps", "PhDevice", "PhPhyphox", "PhOS",
           "PhNoise", "PhNoiseDur", "PhNoiseRatio", "PhImbRatio", "PhRubRatio", "PhLooseRatio", "PhMatchedHz", "PhMatchedFr", "PhThrSOne",
           "PhThrSOneN", "PhThrSFourteen", "PhThrSFourteenN", "PhBadN", "PhFoldsN", "PhBadDrMed",
           "PhBadDrMax", "PhBadLow", "PhOkDrMed", "PhMonK", "PhMonVal", "PhMonNormFrac", "PhMonImbT",
           "PhMonRubT", "PhMonRubSpe", "PhMonLooseFrac", "PhAucMin", "PhAucMax", "PhFarMin", "PhFarMax", "PhFsMin",
           "PhFsMax", "PhAucFr", "PhMatchedComb", "PhImbIf", "PhImbT", "PhAucOrdMin", "PhAucOrdMax", "PhSpFarB",
           "PhSpFarBR", "PhSpFarO", "PhSpFarOR", "PhSpDrB", "PhSpDrBR"]
write("phone_numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{ph_macros.get(k, '?')}}}" for k in PH_KEYS))

# ---------------- cac con so le dung trong van ban (macro)
a3, c3 = fd.get("a3", {}), fd.get("c3", {})
macros = {
    "AeAngle": sci(a3.get("final_angle")),
    "AeGap": sci(a3.get("final_gap")),
    "BsixKSp": f"${num(fd['b6_ks_p'], 3)}$" if "b6_ks_p" in fd else "[?]",
    "CwruK": str(fd.get("cwru_monitor_k", "?")),
    "JLkBound": str(c3.get("k_bound", "?")),
    "JLnPairs": f"{c3['n_pairs']:,}".replace(",", ".") if "n_pairs" in c3 else "?",
}
write("numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()))
print("da sinh:", sorted(p.name for p in GEN.glob("*.tex")))

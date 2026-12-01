"""Nhap ca thu muc file phyphox vao du an (data/raw + data/manifest.csv).

    python scripts/import_phyphox.py D:\\ML\\DuLieuQuat

Ten file phai theo mau <trang thai>_muc<toc do>_<lan>.zip, trang thai la mot trong
binhthuong/normal, matcanbang/imbalance, longchande/loose, coxat/rub (vd. coxat_muc2_3.zip).
File duoc sao nguyen ban; ma phien s001, s002, ... cap theo thoi diem bat dau ghi (meta/time.csv).
Chay lai nhieu lan an toan: file da co trong manifest duoc bo qua.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from webapp.datastore import DataStore  # noqa: E402


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    res = DataStore(ROOT).import_folder(sys.argv[1])
    for r in res["added"]:
        q = r["quality"]
        warn = ("  CANH BAO: " + "; ".join(q["warnings"])) if q.get("warnings") else ""
        print(f"+ {r['session_id']}  {r['condition']:9s} toc do {r['speed']}  {r['date']}  "
              f"{q['fs']:.0f} Hz  {q['duration']:.0f} s  <- {Path(r['file']).name}{warn}")
    for r in res["skipped"]:
        print(f"- bo qua {r['file']}: {r['reason']}")
    print(f"Da them {len(res['added'])} phien, bo qua {len(res['skipped'])} file. Manifest: data/manifest.csv")


if __name__ == "__main__":
    main()

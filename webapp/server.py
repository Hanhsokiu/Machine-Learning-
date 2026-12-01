"""May chu web cho De tai 8 (thu vien chuan Python). Chay: python web_app.py

Bao mat (may chu chi phuc vu chinh may cua ban):
  - chi lang nghe 127.0.0.1; tu choi Host la (chong DNS rebinding);
  - moi yeu cau POST phai co header X-Detai8 va Origin dung (chong trang web la gui lenh toi may chu);
  - file chi duoc doc trong reports/ va webapp/static/ (chong di nguoc thu muc).
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import shutil
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.d_pipeline import check_design  # noqa: E402
from webapp import analysis  # noqa: E402
from webapp.datastore import DataStore  # noqa: E402
from webapp.runner import Runner, Step  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 300 * 1024 * 1024
CWRU_URL = "https://github.com/srigas/CWRU_Bearing_NumPy.git"
RUN_ALL = ["test", "c12", "c3", "cwru", "phone", "figures", "tables", "pdf"]


def jsonable(o):
    """Chuyen ve kieu JSON chuan: NaN/inf -> null, kieu numpy -> kieu Python."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, Path):
        return str(o)
    return o


def build_steps(root: Path, store: DataStore) -> dict:
    py = sys.executable
    cwru = root / "data" / "external" / "CWRU_Bearing_NumPy"
    rep = root / "reports"

    def latex():
        if shutil.which("latexmk") and shutil.which("perl"):
            return [["latexmk", "-g", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]]
        return [["xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]] * 2

    def phone_reason():
        rows = store.rows()
        if not rows:
            return "chưa có dữ liệu điện thoại (tab Dữ liệu điện thoại)"
        errs = check_design(rows)
        return "; ".join(errs) or None

    steps = [
        Step("test", "Kiểm thử tự động", "Phần A đối chiếu scikit-learn + ứng dụng web (~15 giây)",
             lambda: [[py, "-m", "pytest", "-q", "tests"]], root),
        Step("c12", "C1–C2", "Tính tay PCA; hiệp phương sai vs tương quan",
             lambda: [[py, "experiments/c1_c2_pca_basics.py"]], root, stdout_to=rep / "c1_c2_output.txt"),
        Step("c3", "C3 Johnson–Lindenstrauss", "Phân phối tỷ số méo theo k",
             lambda: [[py, "experiments/c3_johnson_lindenstrauss.py"]], root, stdout_to=rep / "c3_output.txt"),
        Step("c4", "C4 Benchmark SVD", "SVD đầy đủ / ngẫu nhiên / lặp lũy thừa (~7 phút)",
             lambda: [[py, "experiments/c4_svd_benchmark.py"]], root, stdout_to=rep / "c4_output.txt"),
        Step("cwru_dl", "Tải dữ liệu CWRU", "git clone ~630 MB (chỉ cần một lần)",
             lambda: [["git", "clone", "--depth", "1", CWRU_URL, str(cwru)]], root,
             skip_reason=lambda: "đã có dữ liệu" if (cwru / "Data").exists()
             else (None if shutil.which("git") else "chưa cài Git")),
        Step("cwru", "Kiểm định ngoài CWRU", "48 kHz → 200 Hz; bỏ-một-mức-tải (~1–2 phút)",
             lambda: [[py, "experiments/cwru_validation.py", "--data", str(cwru / "Data"),
                       "--out", "reports/results/cwru.json"]], root,
             skip_reason=lambda: None if (cwru / "Data").exists() else "chưa tải dữ liệu CWRU"),
        Step("demo", "Demo mô phỏng Phần D", "Chỉ để kiểm thử quy trình (~2 phút)",
             lambda: [[py, "experiments/d_pipeline.py", "--synthetic", "--features", f,
                       "--out", f"reports/results/demo_{f}.json"] for f in ("bands", "orders")], root),
        Step("phone", "Phần D – dữ liệu điện thoại", "Đánh giá trên data/manifest.csv (~1–2 phút)",
             lambda: [[py, "experiments/d_pipeline.py", "--manifest", str(store.manifest), "--features", f,
                       "--out", f"reports/results/phone_{f}.json"] for f in ("bands", "orders")], root,
             skip_reason=phone_reason),
        Step("figures", "Sinh hình", "Toàn bộ hình của báo cáo", lambda: [[py, "experiments/make_figures.py"]], root),
        Step("tables", "Sinh bảng LaTeX", "Từ reports/results/*.json",
             lambda: [[py, "experiments/make_tables.py"]], root),
        Step("pdf", "Biên dịch PDF", "Báo cáo reports/latex/main.pdf", latex, root / "reports" / "latex",
             skip_reason=lambda: None if shutil.which("xelatex") else "chưa cài MiKTeX/TeX Live (dùng Overleaf)"),
    ]
    return {s.id: s for s in steps}


class App:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.store = DataStore(self.root)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg",
               "PYTHONPATH": os.pathsep.join(filter(None, [str(self.root), os.environ.get("PYTHONPATH")]))}
        self.steps = build_steps(self.root, self.store)
        self.runner = Runner(self.steps, env)
        self.allowed_hosts: set = set()
        self.allowed_origins: set = set()

    def set_port(self, port: int) -> None:
        configured_hosts = {item.strip().lower() for item in os.getenv("ALLOWED_HOSTS", "").split(",") if item.strip()}
        hosts = set(configured_hosts)
        # Render's internal health check may send Host with the service port
        # (for example, machine-learning.onrender.com:10000). Allow that exact
        # port when ALLOWED_HOSTS contains the documented bare hostname.
        for host in configured_hosts:
            try:
                parsed_host = urlparse(f"//{host}")
                hostname = parsed_host.hostname
                has_port = parsed_host.port is not None
            except ValueError:  # Keep malformed entries from breaking startup.
                continue
            if hostname and not has_port:
                host_with_port = f"[{hostname}]:{port}" if ":" in hostname else f"{hostname}:{port}"
                hosts.add(host_with_port)
        origins = {item.strip().rstrip("/") for item in os.getenv("ALLOWED_ORIGINS", "").split(",") if item.strip()}
        self.allowed_hosts = hosts or {f"127.0.0.1:{port}", f"localhost:{port}"}
        self.allowed_origins = origins or {
            f"http://127.0.0.1:{port}", f"http://localhost:{port}"
        }

    def results(self) -> dict:
        res_dir, fig_dir = self.root / "reports" / "results", self.root / "reports" / "figures"
        data, mtimes = {}, {}
        for f in sorted(res_dir.glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(d, dict):   # ban ghi tung phien/tung lan chia chi dung cho bao cao -> khong gui
                    d = {k: v for k, v in d.items() if not (k.endswith("_per_session") or "_folds" in k)}
                data[f.stem] = d
                mtimes[f.stem] = f.stat().st_mtime
            except (OSError, ValueError):
                pass
        texts = {}
        for name in ("c1_c2_output.txt", "c3_output.txt", "c4_output.txt"):
            p = self.root / "reports" / name
            if p.exists():
                texts[name] = p.read_text(encoding="utf-8", errors="replace")
        pdf = self.root / "reports" / "latex" / "main.pdf"
        cwru = self.root / "data" / "external" / "CWRU_Bearing_NumPy" / "Data"
        return {"results": data, "mtimes": mtimes, "texts": texts,
                "figures": {p.stem: p.stat().st_mtime for p in fig_dir.glob("*.png")},
                "pdf": pdf.exists(), "pdf_mtime": pdf.stat().st_mtime if pdf.exists() else None,
                "env": {"python": sys.version.split()[0], "git": bool(shutil.which("git")),
                        "xelatex": bool(shutil.which("xelatex")), "cwru_data": cwru.exists(),
                        "manifest": self.store.manifest.exists()}}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"     # tren Windows, SO_REUSEADDR cho phep 'chiem' cong dang dung


class Handler(BaseHTTPRequestHandler):
    server_version = "DeTai8/2.0"

    def log_message(self, fmt, *args):  # khong in moi yeu cau ra terminal
        pass

    @property
    def app(self) -> App:
        return self.server.app

    # ------------------------------------------------------------ tra loi
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(jsonable(obj), ensure_ascii=False, allow_nan=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _err(self, code: int, msg: str) -> None:
        self._json(code, {"error": msg})

    def _file(self, base: Path, rel: str) -> None:
        base = base.resolve()
        target = (base / rel).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            return self._err(404, "không tìm thấy")
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "text/javascript"):
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

    # ------------------------------------------------------------ bao mat
    def _guard(self, post: bool = False) -> bool:
        if self.headers.get("Host", "").lower() not in self.app.allowed_hosts:
            self._err(403, "Host không hợp lệ")
            return False
        if post:
            origin = self.headers.get("Origin")
            if origin is not None and origin.rstrip("/") not in self.app.allowed_origins:
                self._err(403, "Origin không hợp lệ")
                return False
            if self.headers.get("X-Detai8") != "1":
                self._err(403, "thiếu header X-Detai8")
                return False
        return True

    def _dispatch(self, fn, *args) -> None:
        try:
            fn(*args)
        except ValueError as e:
            self._err(400, str(e))
        except RuntimeError as e:
            self._err(409, str(e))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._err(500, f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------ GET
    def do_GET(self):
        if self._guard():
            u = urlparse(self.path)
            self._dispatch(self._get, u.path, {k: v[0] for k, v in parse_qs(u.query).items()})

    def _get(self, path: str, q: dict) -> None:
        app = self.app
        if path in ("/", "/index.html"):
            return self._file(STATIC, "index.html")
        if path.startswith("/static/"):
            return self._file(STATIC, unquote(path[len("/static/"):]))
        if path.startswith("/files/"):
            return self._file(app.root / "reports", unquote(path[len("/files/"):]))
        if path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        if path == "/api/steps":
            return self._json(200, [{"id": s.id, "name": s.name, "desc": s.desc, "skip": s.skip_reason()}
                                    for s in app.steps.values()])
        if path == "/api/status":
            return self._json(200, app.runner.snapshot(int(q.get("since", 0) or 0), q.get("run")))
        if path == "/api/results":
            return self._json(200, app.results())
        if path == "/api/data":
            return self._json(200, app.store.summary())
        if path == "/api/session":
            return self._json(200, analysis.session_view(app.store, q.get("id", "")))
        if path == "/api/monitor/options":
            return self._json(200, {"phone": [{k: r[k] for k in ("session_id", "condition", "speed")}
                                              for r in app.store.rows()],
                                    "cwru": analysis.cwru_options(app.root)})
        if path == "/api/monitor":
            if q.get("source") == "cwru":
                return self._json(200, analysis.cwru_monitor(app.root, q.get("fault", "")))
            return self._json(200, analysis.phone_monitor(app.store, q.get("id", ""), q.get("kind", "orders")))
        self._err(404, "không tìm thấy")

    # ------------------------------------------------------------ POST
    def do_POST(self):
        if self._guard(post=True):
            u = urlparse(self.path)
            self._dispatch(self._post, u.path, {k: v[0] for k, v in parse_qs(u.query).items()})

    def _post(self, path: str, q: dict) -> None:
        app = self.app
        if path == "/api/run":
            sid = q.get("step", "")
            ids = RUN_ALL if sid == "all" else [sid]
            if any(i not in app.steps for i in ids):
                raise ValueError("bước không hợp lệ")
            return self._json(200, {"run_id": app.runner.start(ids)})
        if path == "/api/stop":
            return self._json(200, {"stopped": app.runner.stop()})
        if path == "/api/upload":
            n = int(self.headers.get("Content-Length", 0) or 0)
            if n <= 0:
                raise ValueError("không có dữ liệu file")
            if n > MAX_UPLOAD:
                self.close_connection = True
                return self._err(413, "file quá lớn (tối đa 300 MB)")
            data = self.rfile.read(n)
            row = app.store.add(data, unquote(self.headers.get("X-Filename", "")), q.get("condition", ""),
                                q.get("speed", ""), q.get("date", ""), q.get("phone", ""), q.get("notes", ""))
            return self._json(200, row)
        if path == "/api/delete":
            return self._json(200, {"moved": app.store.remove(q.get("id", ""))})
        if path == "/api/import":
            return self._json(200, app.store.import_folder(q.get("folder", "")))
        self._err(404, "không tìm thấy")


def make_server(app: App, port: int = 8000, tries: int = 20, host: str = "127.0.0.1") -> Server:
    last = None
    for p in (range(port, port + tries) if port else [0]):
        try:
            srv = Server((host, p), Handler)
            break
        except OSError as e:
            last = e
    else:
        raise OSError(f"không mở được cổng nào từ {port} đến {port + tries - 1}: {last}")
    srv.app = app
    app.set_port(srv.server_address[1])
    return srv


def main(argv=None):
    ap = argparse.ArgumentParser(description="Giao diện web Đề tài 8")
    ap.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    ap.add_argument("--no-browser", action="store_true", help="không tự mở trình duyệt")
    a = ap.parse_args(argv)
    app = App()
    srv = make_server(app, a.port, host=a.host)
    url = f"http://{a.host}:{srv.server_address[1]}"
    if srv.server_address[1] != a.port:
        print(f"Cổng {a.port} đang bận, dùng cổng {srv.server_address[1]}.")
    print(f"Giao diện web: {url}   (Ctrl+C để dừng)")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.runner.stop()
        srv.server_close()
        print("Đã dừng máy chủ.")


if __name__ == "__main__":
    main()

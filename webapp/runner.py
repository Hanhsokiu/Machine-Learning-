"""Chay cac buoc cua du an (tien trinh con) trong luong nen: nhat ky truc tiep, tien do, dung giua chung."""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


@dataclass
class Step:
    id: str
    name: str
    desc: str
    commands: Callable[[], list]          # tra ve danh sach lenh (moi lenh la list cac tham so)
    cwd: Path
    skip_reason: Callable[[], Optional[str]] = field(default=lambda: None)
    stdout_to: Optional[Path] = None      # luu toan bo stdout vao file khi buoc thanh cong (vd. C4)


def kill_tree(p: subprocess.Popen) -> None:
    """Dung tien trinh con VA cac tien trinh chau (vd. latexmk -> xelatex)."""
    if p.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=20)
        else:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:  # noqa: BLE001
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass


class Runner:
    MAX_LOG = 6000

    def __init__(self, steps: dict, env: dict):
        self.steps = steps
        self.env = env
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.state = {"run_id": 0, "running": False, "cancel": False, "plan": [], "index": -1, "current": None,
                      "log": [], "log_offset": 0, "summary": [], "started": None, "finished": None}

    # ------------------------------------------------------------ nhat ky
    def log(self, line: str) -> None:
        with self.lock:
            st = self.state
            st["log"].append(line.rstrip("\r\n"))
            if len(st["log"]) > self.MAX_LOG:
                drop = len(st["log"]) - self.MAX_LOG + 1000
                del st["log"][:drop]
                st["log_offset"] += drop

    def snapshot(self, since: int = 0, run_id=None) -> dict:
        with self.lock:
            st = self.state
            if run_id is None or str(run_id) != str(st["run_id"]):
                since = 0
            start = max(0, since - st["log_offset"])
            elapsed = ((st["finished"] or time.time()) - st["started"]) if st["started"] else 0.0
            return {"run_id": st["run_id"], "running": st["running"], "cancel": st["cancel"], "plan": list(st["plan"]),
                    "index": st["index"], "current": st["current"], "elapsed": round(elapsed, 1),
                    "log": st["log"][start:], "n": st["log_offset"] + len(st["log"]), "summary": list(st["summary"])}

    # ------------------------------------------------------------ dieu khien
    def start(self, ids: list) -> int:
        with self.lock:
            if self.state["running"]:
                raise RuntimeError("đang chạy một bước khác; hãy chờ hoặc bấm Dừng")
            self.state.update(run_id=self.state["run_id"] + 1, running=True, cancel=False,
                              plan=[self.steps[i].name for i in ids], index=-1, current=None, log=[], log_offset=0,
                              summary=[], started=time.time(), finished=None)
            run_id = self.state["run_id"]
        threading.Thread(target=self._work, args=(ids,), daemon=True).start()
        return run_id

    def stop(self) -> bool:
        with self.lock:
            if not self.state["running"]:
                return False
            self.state["cancel"] = True
            p = self.proc
        if p is not None:
            kill_tree(p)
        return True

    # ------------------------------------------------------------ thuc thi
    def _add(self, step: Step, status: str, sec: float, note: str = "") -> None:
        with self.lock:
            self.state["summary"].append({"id": step.id, "name": step.name, "status": status,
                                          "sec": round(sec, 1), "note": note})

    def _work(self, ids: list) -> None:
        try:
            for i, sid in enumerate(ids):
                step = self.steps[sid]
                if self.state["cancel"]:
                    self._add(step, "ĐÃ DỪNG", 0, "không chạy vì đã bấm Dừng")
                    continue
                with self.lock:
                    self.state["index"] = i
                self._run_step(step)
        finally:
            cancelled = self.state["cancel"]
            with self.lock:
                self.state.update(running=False, current=None, finished=time.time(), index=len(ids))
            self.log("\n--- đã dừng ---" if cancelled else "\n--- xong ---")

    def _run_step(self, st: Step) -> None:
        reason = st.skip_reason()
        if reason:
            self.log(f"[bỏ qua] {st.name}: {reason}")
            self._add(st, "BỎ QUA", 0, reason)
            return
        with self.lock:
            self.state["current"] = st.name
        self.log(f"\n=== {st.name} ===")
        t0, ok, note, out = time.time(), True, "", []
        for cmd in st.commands():
            self.log("$ " + " ".join(map(str, cmd)))
            kw = dict(cwd=str(st.cwd), env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, encoding="utf-8", errors="replace")
            if os.name == "nt":
                kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                kw["start_new_session"] = True
            try:
                p = subprocess.Popen([str(c) for c in cmd], **kw)
            except FileNotFoundError:
                ok, note = False, f"không tìm thấy chương trình '{cmd[0]}'"
                self.log("LỖI: " + note)
                break
            with self.lock:
                self.proc = p
            for line in p.stdout:
                out.append(line)
                if "warning" not in line.lower():
                    self.log(line)
            p.wait()
            with self.lock:
                self.proc = None
            if self.state["cancel"]:
                ok, note = False, "đã dừng giữa chừng"
                break
            if p.returncode != 0:
                last = next((ln.strip() for ln in reversed(out) if ln.strip()), "")
                ok, note = False, f"mã thoát {p.returncode}: {last[:200]}"
                self.log(f"LỖI: mã thoát {p.returncode}")
                break
        if ok:
            note = next((ln.strip() for ln in reversed(out) if ln.strip()), "")[:160]
            if st.stdout_to is not None:
                st.stdout_to.parent.mkdir(parents=True, exist_ok=True)
                st.stdout_to.write_text("".join(out), encoding="utf-8")
        status = "ĐÃ DỪNG" if self.state["cancel"] else ("ĐẠT" if ok else "LỖI")
        self._add(st, status, time.time() - t0, note)

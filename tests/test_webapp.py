"""Kiem thu ung dung web va luong du lieu Phan D. Chay: python -m pytest -q tests/

Moi kiem thu dung thu muc tam (tmp_path): khong dong cham du lieu that cua nhom.
"""
import http.client
import io
import json
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest

from lowrank.features import (check_and_resample, extract_phyphox_zip, load_phyphox_file, parse_phyphox_text,
                              phyphox_zip_meta)
from lowrank.simulate import simulate_fan
from experiments.d_pipeline import alarm_runs, check_design, clean_json, common_fs, read_manifest_rows, valid_orders
from webapp.datastore import DataStore, parse_session_name
from webapp.server import App, make_server


def phyphox_csv(cond="normal", rpm=1100, fs=200, duration=40, seed=0, semicolon=False):
    t, a = simulate_fan(cond, rpm, fs=fs, duration=duration, rng=seed)
    sep = ";" if semicolon else ","
    num = (lambda v: f"{v:.6E}".replace(".", ",")) if semicolon else (lambda v: f"{v:.6E}")
    head = sep.join(['"Time (s)"', '"Acceleration x (m/s^2)"', '"Acceleration y (m/s^2)"',
                     '"Acceleration z (m/s^2)"', '"Absolute acceleration (m/s^2)"'])
    rows = [sep.join(num(v) for v in (ti, *ai, np.linalg.norm(ai))) for ti, ai in zip(t, a)]
    return "\n".join([head] + rows) + "\n"


def phyphox_zip(text, brand="samsung", model="SM-A546E", start=None):
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("Raw Data.csv", text)
        f.writestr("meta/device.csv", f'"property","value"\n"version","1.2.1"\n"deviceBrand","{brand}"\n'
                                      f'"deviceModel","{model}"\n')
        if start is not None:   # giong meta/time.csv cua phyphox: thoi diem bat dau ghi (Unix time)
            f.writestr("meta/time.csv", '"event","experiment time","system time","system time text"\n'
                                        f'"START",0.0,{start},"2026-12-01 10:{int(start) % 60:02d}:00.000 UTC+07:00"\n'
                                        f'"PAUSE",40.0,{start + 40},"x"\n')
    return z.getvalue()


# ------------------------------------------------------------------ doc du lieu
def test_parse_comma_and_semicolon_equal():
    a = parse_phyphox_text(phyphox_csv(seed=1))
    b = parse_phyphox_text(phyphox_csv(seed=1, semicolon=True))
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        parse_phyphox_text("hello\nworld\n")


def test_zip_extract_reads_device():
    text, device = extract_phyphox_zip(phyphox_zip(phyphox_csv()))
    assert device == "samsung SM-A546E" and parse_phyphox_text(text)[1].shape[1] == 3


def test_downsampling_is_antialiased():
    """Ton 150 Hz ghi o 400 Hz, dua ve 200 Hz: khong duoc gap nguoc thanh dinh gia 50 Hz."""
    t = np.arange(0, 4, 1 / 400)
    x = np.sin(2 * np.pi * 150 * t)
    u, fs, _ = check_and_resample(t, np.column_stack([x, x, x]), fs_target=200)
    assert fs == 200 and np.abs(np.fft.rfft(u[:, 0])).max() / len(u) * 2 < 0.01


def test_common_fs_tolerates_jitter():
    assert common_fs([199.6, 400]) == 200 and common_fs([98.5]) == 100 and common_fs([49.9]) == 50


def test_manifest_semicolon_and_bom(tmp_path):
    p = tmp_path / "m.csv"
    p.write_bytes("﻿file;session_id;condition;speed\nx.csv;s001;normal;1\n".encode("utf-8"))
    assert read_manifest_rows(p)[0]["file"] == "x.csv"


def test_t2_contributions_sum_to_t2():
    """Phan ra dong gop T^2 (Alcala & Qin 2011) va SPE: tong tung phan bang dung thong ke."""
    from lowrank import PCAMonitor
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 8)) @ rng.standard_normal((8, 8))
    m = PCAMonitor(3).fit(X)
    x = rng.standard_normal((5, 8)) * 3
    assert np.allclose(m.contributions_t2(x).sum(1), m.t2(x)) and np.allclose(m.contributions(x).sum(1), m.spe(x))


def test_check_design_and_clean_json():
    assert check_design([{"condition": "normal"}] * 2)
    assert not check_design([{"condition": "normal"}] * 4 + [{"condition": "rub"}])
    assert clean_json({"a": [float("nan"), 1.0]}) == {"a": [None, 1.0]}


# ------------------------------------------------------------------ DataStore
def test_datastore_add_remove(tmp_path):
    st = DataStore(tmp_path)
    r1 = st.add(phyphox_csv().encode(), "a.csv", "normal", 1, notes="=SUM(A1)")
    r2 = st.add(phyphox_zip(phyphox_csv(seed=2)), "b.zip", "rub", "2")
    assert (r1["session_id"], r2["session_id"]) == ("s001", "s002")
    assert r2["phone"] == "samsung SM-A546E" and r1["notes"].startswith("'=")      # chong cong thuc Excel
    assert (tmp_path / "data/raw/s002_rub_v2.zip").exists()                          # ZIP giu nguyen ban
    assert (tmp_path / "data/raw/s001_normal_v1.csv").exists()
    with pytest.raises(ValueError):
        st.add(phyphox_csv().encode(), "c.csv", "broken", 1)
    with pytest.raises(ValueError):
        st.add(b"x", "c.xlsx", "normal", 1)
    st.remove("s001")
    assert [r["session_id"] for r in st.rows()] == ["s002"]
    assert len(list((tmp_path / "data/raw/_trash").iterdir())) == 1
    assert st.add(phyphox_csv().encode(), "d.csv", "normal", 3)["session_id"] == "s003"
    st.remove("s003")                                          # xoa phien MOI NHAT ...
    assert st.add(phyphox_csv().encode(), "e.csv", "normal", 3)["session_id"] == "s004"   # ... ma s003 khong bi dung lai


def test_zip_meta_and_loader(tmp_path):
    data = phyphox_zip(phyphox_csv(seed=3), brand="Apple", model="iPhone12,1", start=1796049327.2)
    meta = phyphox_zip_meta(data)
    assert meta["device"] == "Apple iPhone12,1" and meta["phyphox_version"] == "1.2.1"
    assert meta["n_start"] == 1 and abs(meta["start_unix"] - 1796049327.2) < 1e-6
    (tmp_path / "a.zip").write_bytes(data)
    (tmp_path / "a.csv").write_text(phyphox_csv(seed=3))
    za, ca = load_phyphox_file(tmp_path / "a.zip"), load_phyphox_file(tmp_path / "a.csv")
    assert np.allclose(za[0], ca[0]) and np.allclose(za[1], ca[1])


def test_parse_session_name():
    assert parse_session_name("binhthuong_muc1_2") == ("normal", 1, 2)
    assert parse_session_name("matcanbang_muc3_1") == ("imbalance", 3, 1)
    assert parse_session_name("longchande_muc2_3") == ("loose", 2, 3)
    assert parse_session_name("coxat_muc1_1") == ("rub", 1, 1)
    assert parse_session_name("1130_normal_v2_01") == ("normal", 2, 1)
    assert parse_session_name("iphone11") is None and parse_session_name("binhthuong_muc4_1") is None


def test_import_folder(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    # thu tu ghi (meta/time.csv) khac thu tu ten file: ma phien phai theo thoi diem ghi
    (src / "coxat_muc2_1.zip").write_bytes(phyphox_zip(phyphox_csv("rub", 1100, seed=1), start=1000.0))
    (src / "binhthuong_muc1_1.zip").write_bytes(phyphox_zip(phyphox_csv(seed=2), start=500.0))
    (src / "iphone11.zip").write_bytes(phyphox_zip(phyphox_csv(seed=3), start=100.0))   # ten khong dung mau
    (src / "ghichu.txt").write_text("bo qua")
    st = DataStore(tmp_path / "proj")
    r = st.import_folder(src)
    assert [(a["session_id"], a["condition"], a["speed"]) for a in r["added"]] == [("s001", "normal", "1"),
                                                                                  ("s002", "rub", "2")]
    assert [x["file"] for x in r["skipped"]] == ["iphone11.zip"]
    assert (tmp_path / "proj/data/raw/coxat_muc2_1.zip").read_bytes() == (src / "coxat_muc2_1.zip").read_bytes()
    assert st.rows()[0]["phone"] == "samsung SM-A546E" and st.quality(st.rows()[0])["fs"] == 200
    r2 = st.import_folder(src)                                 # nhap lai: khong trung phien
    assert not r2["added"] and len(st.rows()) == 2
    with pytest.raises(ValueError):
        st.import_folder(tmp_path / "khong_co")


def test_orders_below_nyquist_and_alarm_rule():
    assert valid_orders(100.0) == (0.5, 1, 1.5, 2)            # iPhone 100 Hz: chi bac <= 2 duoi Nyquist
    assert 4 in valid_orders(200.0) and 5 not in valid_orders(200.0)
    s = np.array([0, 5, 0, 5, 0, 5, 5, 5, 0, 0])
    # cua so i bao dong khi >= 3 trong 5 cua so (i-4..i) vuot nguong: lan dau o i = 5 (cac vi tri 1, 3, 5)
    assert alarm_runs(s, 1).tolist() == [False] * 5 + [True] * 5
    assert not alarm_runs(np.array([5, 0, 0, 5, 0, 0, 5]), 1).any()


# ------------------------------------------------------------------ may chu web
@pytest.fixture()
def server(tmp_path):
    (tmp_path / "reports" / "results").mkdir(parents=True)
    (tmp_path / "reports" / "results" / "x.json").write_text('{"auc": [NaN, 0.5]}')   # NaN phai thanh null
    app = App(tmp_path)
    srv = make_server(app, port=0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def call(port, method, path, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    h = {"Host": host or f"127.0.0.1:{port}", **(headers or {})}
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def upload(port, text_or_bytes, name, cond, speed):
    body = text_or_bytes.encode() if isinstance(text_or_bytes, str) else text_or_bytes
    return call(port, "POST", f"/api/upload?condition={cond}&speed={speed}", body,
                {"X-Detai8": "1", "X-Filename": name, "Content-Type": "application/octet-stream"})


def test_server_security(server):
    assert call(server, "GET", "/")[0] == 200
    assert call(server, "GET", "/api/steps", host="evil.example:80")[0] == 403          # DNS rebinding
    assert call(server, "POST", "/api/run?step=test")[0] == 403                       # thieu X-Detai8
    assert call(server, "POST", "/api/run?step=test", headers={"X-Detai8": "1", "Origin": "http://evil.example"})[0] == 403
    assert call(server, "GET", "/static/..%2F..%2Fpyproject.toml")[0] == 404
    assert call(server, "GET", "/files/..%2F..%2Fdata")[0] == 404


def test_server_results_are_strict_json(server):
    status, data = call(server, "GET", "/api/results")
    assert status == 200
    json.loads(data, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))  # khong co NaN
    assert json.loads(data)["results"]["x"]["auc"] == [None, 0.5]


def test_server_data_flow_and_monitor(server):
    for i, (cond, sp, rpm) in enumerate([("normal", 1, 900), ("normal", 1, 900), ("normal", 2, 1100),
                                         ("normal", 2, 1100), ("imbalance", 1, 900)]):
        assert upload(server, phyphox_csv(cond, rpm, seed=i), f"f{i}.csv", cond, sp)[0] == 200
    s, d = call(server, "GET", "/api/data")
    d = json.loads(d)
    assert len(d["sessions"]) == 5 and d["ready"] and d["counts"]["normal"]["1"] == 2
    s, v = call(server, "GET", "/api/session?id=s005")
    v = json.loads(v)
    assert s == 200 and abs(v["f_rot"] - 15.0) < 0.5          # 900 vong/phut = 15 Hz
    s, m = call(server, "GET", "/api/monitor?source=phone&id=s005&kind=orders")
    m = json.loads(m)
    assert s == 200 and m["rate_after"] > 0.8
    # mat can bang: luc huong kinh 1x -> bac 1x tren truc x/y nam trong nhom dong gop lon nhat vao T^2
    assert any(c["name"] in ("order1_x", "order1_y", "order1_mag") for c in m["contrib_t2"][:3]), m["contrib_t2"][:3]
    fault_rate = m["rate_after"]
    s, m = call(server, "GET", "/api/monitor?source=phone&id=s001")
    m = json.loads(m)
    assert s == 200 and m["rate_after"] < fault_rate          # phien binh thuong it vuot nguong hon phien loi
    assert m["warning"]                                       # chi 2-3 phien normal -> phai canh bao do tin cay
    assert call(server, "GET", "/api/monitor?source=phone&id=s999")[0] == 400
    assert call(server, "POST", "/api/delete?id=s005", headers={"X-Detai8": "1"})[0] == 200
    assert len(json.loads(call(server, "GET", "/api/data")[1])["sessions"]) == 4
    assert call(server, "POST", "/api/import?folder=/khong/co/thu/muc", headers={"X-Detai8": "1"})[0] == 400
    assert call(server, "POST", "/api/import?folder=/tmp")[0] == 403                  # thieu X-Detai8

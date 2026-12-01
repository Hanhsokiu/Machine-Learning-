"use strict";
/* Giao dien Bang dieu khien De tai 8 */
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const NAMES = {pca_t2: "PCA T²", pca_spe: "PCA SPE", pca_comb: "PCA T²+SPE", kpca: "PCA hàm nhân",
               ae: "Tự mã hóa MLP", ocsvm: "SVM một lớp", iforest: "Rừng cô lập"};
const BASE = {frot_knn: "Chỉ f_r (đối chứng)"};
const COND = {normal: "Bình thường", imbalance: "Mất cân bằng", loose: "Lỏng chân đế", rub: "Cọ xát"};
const FIGCAP = {
  a1_stability: "A1 – Độ ổn định số: eigh của S so với SVD của Xc",
  a3_linear_ae: "A3 – Bộ tự mã hóa tuyến tính hội tụ về không gian con PCA",
  b5_power: "B5 – Tốc độ hội tụ của lặp lũy thừa và cận lý thuyết",
  b6_qq: "B6 – T² so với phân phối χ²",
  c3_jl: "C3 – Bổ đề Johnson–Lindenstrauss",
  c4_svd: "C4 – Thời gian và sai số các thuật toán SVD",
  cwru_fs: "CWRU – Ảnh hưởng của tần số lấy mẫu",
  cwru_spectra: "CWRU – Phổ bình thường và lỗi",
  cwru_monitor: "CWRU – Biểu đồ giám sát T²/SPE",
  phone_overview: "Phần D – Tần số quay theo thứ tự ghi (trái) và mức rung theo tần số quay (phải)",
  phone_spectra: "Phần D – Phổ ở cùng tần số quay ≈ 18,7 Hz (* = hài bị chồng phổ)",
  phone_alarms_bands: "Phần D – Tỷ lệ cửa sổ vượt ngưỡng của từng phiên (đặc trưng dải tần)",
  phone_alarms_orders: "Phần D – Tỷ lệ cửa sổ vượt ngưỡng của từng phiên (đặc trưng theo bậc)",
  phone_monitor: "Phần D – Giám sát T²/SPE: bình thường → mất cân bằng → cọ xát → lỏng chân đế",
};
const AX = {x: "#1f77b4", y: "#d62728", z: "#2ca02c"};

let R = null, D = null, STEPS = [], lastSnap = null;
let tab = (location.hash || "#tongquan").slice(1);
let runId = null, logN = 0, poll = null, wasRunning = false, pendingMonitor = null, pendingFiles = [];

/* ---------------------------------------------------------------- tien ich */
async function api(path, opts = {}) {
  opts.headers = Object.assign({"X-Detai8": "1"}, opts.headers || {});
  const r = await fetch(path, opts);
  let j = null;
  try { j = await r.json(); } catch (e) { /* khong phai JSON */ }
  if (!r.ok) throw new Error((j && j.error) || `Lỗi HTTP ${r.status}`);
  return j;
}
const post = (path, body, headers) => api(path, {method: "POST", body, headers});

function toast(msg, kind = "") {
  const d = document.createElement("div");
  d.className = kind;
  d.textContent = msg;
  $("toast").appendChild(d);
  setTimeout(() => d.remove(), kind === "e" ? 9000 : 4000);
}

const f = (v, d = 3) => (v == null || !isFinite(v)) ? "–" : Number(v).toFixed(d).replace(".", ",");
const pm = (a, d = 3) => (a && a[0] != null) ? `${f(a[0], d)} ± ${f(a[1], d)}` : "–";
const pct = a => (a && a[0] != null) ? `${f(100 * a[0], 1)} ± ${f(100 * a[1], 1)}` : "–";
const pct1 = v => v == null ? "–" : `${f(100 * v, 1)} %`;
const when = ts => ts ? new Date(ts * 1000).toLocaleString("vi-VN") : "–";
const mmss = s => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const go = t => { tab = t; history.replaceState(null, "", "#" + t); drawTab(); };

/* ---------------------------------------------------------------- tai du lieu */
async function loadSteps() { STEPS = await api("/api/steps"); renderSteps(); }
async function loadResults() {
  R = await api("/api/results");
  const e = R.env;
  $("env").textContent = `Python ${e.python} · Git ${e.git ? "có" : "không"} · XeLaTeX ${e.xelatex ? "có" : "không"}`;
}
async function loadData() { D = await api("/api/data"); }
async function refreshAll() { await Promise.all([loadSteps(), loadResults(), loadData()]); await drawTab(); }

/* ---------------------------------------------------------------- chay cac buoc */
function renderSteps() {
  const s = lastSnap, cur = s && s.running ? s.current : null;
  $("steps").innerHTML = STEPS.map(x => `<div class="step ${cur === x.name ? "active" : ""}"><div><b>${esc(x.name)}</b>` +
    `<small>${esc(x.desc)}</small>${x.skip ? `<em>⚠ ${esc(x.skip)}</em>` : ""}</div>` +
    `<button class="sb" data-run="${x.id}">Chạy</button></div>`).join("");
  document.querySelectorAll("#runall, .sb").forEach(b => { b.disabled = !!(s && s.running); });
}
$("steps").addEventListener("click", e => { const b = e.target.closest("[data-run]"); if (b) run(b.dataset.run); });
$("runall").addEventListener("click", () => run("all"));
$("stopbtn").addEventListener("click", async () => {
  try { await post("/api/stop"); toast("Đã gửi lệnh dừng"); } catch (e) { toast(e.message, "e"); }
});

async function run(id) {
  try {
    await post("/api/run?step=" + encodeURIComponent(id));
    $("logbox").open = true;
    wasRunning = true;
    startPoll();
  } catch (e) { toast(e.message, "e"); }
}
function startPoll() { if (!poll) poll = setInterval(status, 800); status(); }

function summaryTable(s) {
  const cls = {"ĐẠT": "ok", "LỖI": "err", "BỎ QUA": "skip", "ĐÃ DỪNG": "skip"};
  return `<table><tr><th>Bước</th><th>Kết quả</th><th>Thời gian</th><th>Ghi chú</th></tr>` +
    s.summary.map(x => `<tr><td>${esc(x.name)}</td><td class="${cls[x.status] || ""}">${x.status}</td>` +
      `<td>${f(x.sec, 1)} s</td><td class="l">${esc(x.note)}</td></tr>`).join("") + `</table>`;
}

async function status() {
  let s;
  try { s = await api(`/api/status?since=${logN}&run=${runId ?? ""}`); } catch (e) { return; }
  lastSnap = s;
  if (s.run_id !== runId) { $("log").textContent = ""; runId = s.run_id; }
  if (s.log.length) {
    const pre = $("log"), bottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 40;
    pre.textContent += s.log.join("\n") + "\n";
    if (bottom) pre.scrollTop = pre.scrollHeight;
  }
  logN = s.n;
  const n = s.plan.length;
  if (s.running) {
    const i = Math.max(0, s.index);
    $("progress").classList.remove("hidden");
    $("barfill").style.width = `${Math.round(100 * i / Math.max(1, n))}%`;
    $("ptext").textContent = `Bước ${Math.min(i + 1, n)}/${n}: ${s.current || "…"} · ${mmss(s.elapsed)}${s.cancel ? " · đang dừng…" : ""}`;
    $("cur").textContent = "đang chạy";
    $("cur").className = "badge run";
  } else {
    $("progress").classList.add("hidden");
    $("cur").textContent = "sẵn sàng";
    $("cur").className = "badge";
  }
  if (s.summary.length) $("summary").innerHTML = summaryTable(s);
  renderSteps();
  if (s.running) {
    if (!wasRunning) $("logbox").open = true;     // vua mo/tai lai trang khi dang chay: hien nhat ky
    wasRunning = true;
    if (!poll) poll = setInterval(status, 800);
  } else {
    if (poll) { clearInterval(poll); poll = null; }
    if (wasRunning) {
      wasRunning = false;
      const bad = s.summary.filter(x => x.status === "LỖI").length;
      toast(bad ? `Xong, có ${bad} bước lỗi – xem nhật ký` : "Đã chạy xong", bad ? "e" : "o");
      await refreshAll();
    }
  }
}

/* ---------------------------------------------------------------- tab */
const TABS = {
  tongquan: ["Tổng quan", renderOverview],
  dulieu: ["Dữ liệu điện thoại", renderData],
  giamsat: ["Giám sát T²/SPE", renderMonitor],
  phanA: ["Phần A–B", renderA],
  phanC: ["Phần C", renderC],
  cwru: ["CWRU", renderCwru],
  phanD: ["Phần D – kết quả", renderD],
  pdf: ["Báo cáo PDF", renderPdf],
};
async function drawTab() {
  if (!TABS[tab]) tab = "tongquan";
  $("tabs").innerHTML = Object.entries(TABS).map(([k, v]) =>
    `<button data-tab="${k}" class="${k === tab ? "on" : ""}">${v[0]}</button>`).join("");
  try { await TABS[tab][1]($("tab")); } catch (e) {
    console.error(e);
    $("tab").innerHTML = `<div class="warn">Không hiển thị được: ${esc(e.message)}</div>`;
  }
}
$("tabs").addEventListener("click", e => { const b = e.target.closest("[data-tab]"); if (b) go(b.dataset.tab); });
$("tab").addEventListener("click", e => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.go) go(b.dataset.go);
  else if (b.dataset.view) viewSession(b.dataset.view);
  else if (b.dataset.mon) { pendingMonitor = b.dataset.mon; go("giamsat"); }
  else if (b.dataset.del) deleteSession(b.dataset.del);
  else if (b.id === "m_go") runMonitor();
});

/* ---------------------------------------------------------------- bang ket qua dung chung */
const COLS_D = [["auc", "AUC", "high"], ["dr", "Phát hiện (%)", "high", "pct"], ["far", "Báo động giả (%)", "low", "pct"],
  ["far_session", "Phiên BT bị báo (%)", "low", "pct"], ["dr_imbalance", "Mất cân bằng", "high", "pct"],
  ["dr_loose", "Lỏng chân", "high", "pct"], ["dr_rub", "Cọ xát", "high", "pct"],
  ["dr_matched", "Lỗi cùng f_r (%)", "high", "pct"]];
const COLS_S = [["auc", "AUC", "high"], ["far", "Báo động giả (%)", "low", "pct"],
  ["far_session", "Phiên BT bị báo (%)", "low", "pct"], ["dr", "Phát hiện (%)", "high", "pct"]];
const COLS_C = [["auc", "AUC", "high"], ["dr", "Phát hiện (%)", "high", "pct"], ["far", "Báo động giả (%)", "low", "pct"],
  ["dr_type_IR", "Vòng trong", "high", "pct"], ["dr_type_B", "Bi", "high", "pct"], ["dr_type_OR", "Vòng ngoài", "high", "pct"]];
function detTable(agg, cols) {
  const ms = Object.keys(NAMES).filter(m => agg && agg[m]);
  if (!ms.length) return '<p class="note">Chưa có kết quả.</p>';
  const best = {};
  cols.forEach(c => {
    const v = ms.map(m => agg[m][c[0]] && agg[m][c[0]][0]).filter(x => x != null);
    if (v.length) best[c[0]] = c[2] === "low" ? Math.min(...v) : Math.max(...v);
  });
  const cell = (v, c) => c[3] === "pct" ? pct(v) : c[3] === "s" ? pm(v, 1) : pm(v);
  const base = Object.keys(BASE).filter(m => agg && agg[m]).map(m => `<tr class="baseline"><td>${BASE[m]}</td>` +
    cols.map(c => `<td>${cell(agg[m][c[0]], c)}</td>`).join("") + `</tr>`).join("");
  return `<table><tr><th>Phương pháp</th>${cols.map(c => `<th>${c[1]}</th>`).join("")}</tr>` + ms.map(m => `<tr><td>${NAMES[m]}</td>` +
    cols.map(c => {
      const v = agg[m][c[0]], isBest = v && v[0] != null && best[c[0]] != null && Math.abs(v[0] - best[c[0]]) < 1e-12;
      return `<td class="${isBest ? "best" : ""}">${cell(v, c)}</td>`;
    }).join("") + `</tr>`).join("") + base + `</table>`;
}
function fig(n) {
  if (!R.figures[n]) return "";
  return `<figure><img loading="lazy" src="/files/figures/${n}.png?t=${R.figures[n]}" alt="${esc(FIGCAP[n] || n)}">` +
    `<figcaption>${esc(FIGCAP[n] || n)}</figcaption></figure>`;
}

/* ---------------------------------------------------------------- Tong quan */
function nextActions() {
  const a = [], res = R.results, mt = R.mtimes || {};
  if (!D || !D.sessions.length) a.push(["Thu dữ liệu quạt theo Phụ lục A, rồi tải file lên ở tab <b>Dữ liệu điện thoại</b>.", "dulieu"]);
  else if (!D.ready) a.push([`Dữ liệu điện thoại chưa đủ để chạy Phần D: ${esc(D.checks.filter(c => !c.ok).map(c => c.detail || c.label).slice(0, 2).join("; "))}.`, "dulieu"]);
  else if (!res.phone_orders) a.push(["Dữ liệu đã đủ: chạy bước <b>Phần D – dữ liệu điện thoại</b>.", null]);
  else if (D.manifest_mtime && mt.phone_orders < D.manifest_mtime) a.push(["Dữ liệu đã thay đổi sau lần chạy Phần D gần nhất: chạy lại bước <b>Phần D – dữ liệu điện thoại</b>.", null]);
  if (!res.cwru) a.push([R.env.cwru_data ? "Chạy bước <b>Kiểm định ngoài CWRU</b>." : "Chạy bước <b>Tải dữ liệu CWRU</b>, rồi <b>Kiểm định ngoài CWRU</b>.", null]);
  const newest = Math.max(0, ...Object.values(mt));
  if (!R.pdf) a.push(["Chưa có báo cáo PDF: chạy <b>Chạy tất cả</b> (hoặc Sinh hình → Sinh bảng → Biên dịch PDF).", null]);
  else if (newest > R.pdf_mtime) a.push(["Có kết quả mới hơn báo cáo PDF: chạy lại <b>Sinh hình → Sinh bảng → Biên dịch PDF</b>.", null]);
  return a;
}
function renderOverview(el) {
  const e = R.env, res = R.results, mt = R.mtimes || {};
  const st = (ok, t) => ok ? `<span class="ok">✔ ${t}</span>` : `<span class="skip">✘ ${t}</span>`;
  const acts = nextActions();
  let h = `<h3>Việc nên làm tiếp</h3>` + (acts.length
    ? `<ol>${acts.map(([t, g]) => `<li>${t}${g ? ` <button class="ghost small" data-go="${g}">Mở</button>` : ""}</li>`).join("")}</ol>`
    : `<div class="info">Mọi kết quả đã cập nhật. Xem báo cáo ở tab <b>Báo cáo PDF</b>.</div>`);
  h += `<div class="grid2"><div><h3>Tình trạng</h3><table><tr><th>Hạng mục</th><th>Trạng thái</th><th>Cập nhật</th></tr>` +
    `<tr><td>Dữ liệu điện thoại</td><td>${D && D.sessions.length ? `<span class="ok">✔ ${D.sessions.length} phiên</span>` : st(false, "chưa có")}</td><td>${when(D && D.manifest_mtime)}</td></tr>` +
    `<tr><td>Kết quả Phần D</td><td>${st(!!res.phone_orders, "phone_*.json")}</td><td>${when(mt.phone_orders)}</td></tr>` +
    `<tr><td>Kết quả CWRU</td><td>${st(!!res.cwru, "cwru.json")}</td><td>${when(mt.cwru)}</td></tr>` +
    `<tr><td>Dữ liệu CWRU thô</td><td>${st(e.cwru_data, "data/external")}</td><td></td></tr>` +
    `<tr><td>Báo cáo PDF</td><td>${st(R.pdf, "main.pdf")}</td><td>${when(R.pdf_mtime)}</td></tr>` +
    `<tr><td>Git / XeLaTeX</td><td>${st(e.git, "git")} &nbsp; ${st(e.xelatex, "xelatex")}</td><td></td></tr></table></div><div>`;
  const ph = (res.phone_bands && res.phone_bands.session) ? ["bands", "dải tần"] : ["orders", "theo bậc"];
  if (res["phone_" + ph[0]] && res["phone_" + ph[0]].session && res["phone_" + ph[0]].session.pca_comb) {
    const p = res["phone_" + ph[0]].session.pca_comb;
    h += `<h3>Phần D – điện thoại (PCA T²+SPE, đặc trưng ${ph[1]})</h3><div class="cards">` +
      `<div class="kpi"><div class="v">${pm(p.auc)}</div><div class="l">AUC</div></div>` +
      `<div class="kpi"><div class="v">${pct(p.dr)}</div><div class="l">phát hiện (%)</div></div>` +
      `<div class="kpi"><div class="v">${pct(p.far)}</div><div class="l">báo động giả (%)</div></div></div>`;
  }
  if (res.cwru) {
    h += `<h3>CWRU (PCA T²+SPE) theo tần số lấy mẫu</h3><table><tr><th>f<sub>s</sub></th><th>AUC</th><th>Phát hiện (%)</th><th>Báo động giả (%)</th></tr>`;
    for (const s of [48000, 12000, 1000, 200]) {
      const r = res.cwru[`fs${s}_blocks`] && res.cwru[`fs${s}_blocks`].pca_comb;
      if (r) h += `<tr><td>${s.toLocaleString("vi-VN")} Hz</td><td>${pm(r.auc)}</td><td>${pct(r.dr)}</td><td>${pct(r.far)}</td></tr>`;
    }
    h += `</table>`;
  } else h += `<div class="warn">Chưa có kết quả CWRU.</div>`;
  el.innerHTML = h + `</div></div>`;
}

/* ---------------------------------------------------------------- Du lieu dien thoai */
function countsTable() {
  let h = `<table><tr><th>Trạng thái</th>${D.speeds.map(s => `<th>Tốc độ ${s}</th>`).join("")}<th>Tổng</th></tr>`;
  for (const [c, name] of Object.entries(COND)) {
    const row = D.counts[c] || {}, tgt = D.target[c];
    let tot = 0;
    h += `<tr><td>${name}</td>` + D.speeds.map(s => {
      const n = row[s] || 0;
      tot += n;
      return `<td class="${n >= tgt ? "cnt-ok" : n > 0 ? "cnt-low" : "cnt-zero"}">${n}/${tgt}</td>`;
    }).join("") + `<td>${tot}</td></tr>`;
  }
  return h + `</table><p class="note">Ô: số phiên đã có / tối thiểu theo Phụ lục A (6 phiên bình thường và 3 phiên mỗi loại lỗi, ở mỗi tốc độ).</p>`;
}
function sessionsTable() {
  if (!D.sessions.length) return `<div class="info">Chưa có phiên nào. Kéo-thả file xuất từ phyphox vào ô "Thêm phiên ghi".</div>`;
  return `<table><tr><th>Phiên</th><th>Trạng thái</th><th>Tốc độ</th><th>Ngày</th><th>fs (Hz)</th><th>CV Δt</th>` +
    `<th>Khoảng hở</th><th>Thời lượng (s)</th><th title="tần số quay ước lượng (trung vị)">f<sub>r</sub> (Hz)</th>` +
    `<th title="RMS gia tốc đã bỏ thành phần trung bình">RMS (m/s²)</th><th>Đánh giá</th><th>Thao tác</th></tr>` +
    D.sessions.map(s => {
      const q = s.quality || {};
      const ev = q.error ? `<span class="err">✘ ${esc(q.error)}</span>`
        : (q.warnings && q.warnings.length ? `<span class="warncell">⚠ ${esc(q.warnings.join("; "))}</span>` : `<span class="ok">✔ OK</span>`);
      const id = esc(s.session_id);
      return `<tr><td title="${esc(s.file)}${s.notes ? " – " + esc(s.notes) : ""}">${id}</td><td>${esc(COND[s.condition] || s.condition)}</td>` +
        `<td>${esc(s.speed)}</td><td>${esc(s.date)}</td><td>${f(q.fs, 1)}</td><td>${f(q.dt_cv, 3)}</td><td>${q.gaps ?? "–"}</td>` +
        `<td>${f(q.duration, 1)}</td><td>${f(q.f_rot, 2)}</td><td>${f(q.rms, 3)}</td><td class="l">${ev}</td>` +
        `<td><button class="ghost small" data-view="${id}">Xem</button> ` +
        `<button class="ghost small" data-mon="${id}">Giám sát</button> <button class="danger small" data-del="${id}">Xóa</button></td></tr>`;
    }).join("") + `</table>`;
}
async function renderData(el) {
  D = await api("/api/data");
  const today = new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 10);
  let phone = "";
  try { phone = localStorage.getItem("detai8_phone") || ""; } catch (e) { /* trinh duyet chan */ }
  el.innerHTML = `<div class="grid2"><div><h3>1. Thêm phiên ghi</h3>
    <div id="drop" class="drop">Kéo-thả file <b>.zip</b> hoặc <b>.csv</b> xuất từ phyphox vào đây<br>
      <label class="filebtn">hoặc chọn file từ máy<input type="file" id="files" accept=".csv,.zip,.txt" multiple hidden></label></div>
    <div class="form">
      <label>Trạng thái<select id="u_cond">${Object.entries(COND).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select></label>
      <label>Tốc độ quạt<select id="u_speed">${D.speeds.map(s => `<option>${s}</option>`).join("")}</select></label>
      <label>Ngày ghi<input type="date" id="u_date" value="${today}"></label>
      <label>Điện thoại<input id="u_phone" value="${esc(phone)}" placeholder="trống: lấy từ file ZIP"></label>
      <label class="wide">Ghi chú (khối lượng, bán kính, số vòng nới vít…)<input id="u_notes" placeholder="vd. 1,0 g đất nặn ở cánh 2, bán kính 6 cm"></label>
    </div>
    <div class="row"><span id="pending" class="note">Chưa chọn file.</span><button id="u_go" disabled>Tải lên</button></div>
    <div id="u_log"></div>
    <p class="note">Mỗi file là một phiên. Các file chọn cùng lúc dùng chung trạng thái, tốc độ và ghi chú. File được lưu vào
    <code>data/raw/</code> (ZIP của phyphox giữ nguyên bản) và tự thêm vào <code>data/manifest.csv</code>.</p>
    <h3>Hoặc nhập cả thư mục</h3>
    <div class="row"><input id="imp_dir" class="grow" placeholder="vd. D:\ML\DuLieuQuat"><button id="imp_go">Nhập</button></div>
    <p class="note">Tên file phải theo mẫu <code>&lt;trạng thái&gt;_muc&lt;tốc độ&gt;_&lt;lần&gt;.zip</code>, trạng thái là
    <code>binhthuong</code>, <code>matcanbang</code>, <code>longchande</code> hoặc <code>coxat</code> (vd. <code>coxat_muc2_3.zip</code>).
    Mã phiên cấp theo thời điểm ghi; file đã có trong manifest được bỏ qua.</p><div id="imp_log"></div>
    </div><div><h3>2. Tiến độ thu dữ liệu</h3>${countsTable()}
    <ul class="checks">${D.checks.map(c => `<li>${c.ok ? '<span class="ok">✔</span>' : '<span class="err">✘</span>'} ${esc(c.label)}` +
      `${c.detail ? ` <span class="note">(${esc(c.detail)})</span>` : ""}</li>`).join("")}</ul></div></div>
    <h3>3. Danh sách phiên (${D.sessions.length})</h3>${sessionsTable()}<div id="viewer"></div>`;
  bindUpload();
  $("imp_go").addEventListener("click", importFolder);
}
async function importFolder() {
  const dir = $("imp_dir").value.trim();
  if (!dir) { toast("Nhập đường dẫn thư mục", "e"); return; }
  $("imp_go").disabled = true;
  $("imp_log").innerHTML = '<p class="note">⏳ Đang đọc và kiểm tra các file…</p>';
  try {
    const r = await post("/api/import?folder=" + encodeURIComponent(dir));
    const log = r.added.map(a => `<div class="note"><span class="ok">✔</span> ${esc(a.notes.split(";")[0].replace("file gốc: ", ""))} → ` +
      `<b>${esc(a.session_id)}</b> (${esc(COND[a.condition])}, tốc độ ${esc(a.speed)}, ${esc(a.date)})</div>`).join("") +
      r.skipped.map(x => `<div class="note"><span class="skip">–</span> ${esc(x.file)}: ${esc(x.reason)}</div>`).join("");
    toast(`Đã nhập ${r.added.length} phiên, bỏ qua ${r.skipped.length} file`, r.added.length ? "o" : "");
    await Promise.all([loadSteps(), loadResults()]);
    await renderData($("tab"));
    $("imp_log").innerHTML = log;
  } catch (e) {
    toast(e.message, "e");
    $("imp_log").innerHTML = `<p class="err">✘ ${esc(e.message)}</p>`;
    $("imp_go").disabled = false;
  }
}
function bindUpload() {
  const drop = $("drop"), inp = $("files");
  const setFiles = list => {
    pendingFiles = [...list].filter(x => /\.(csv|zip|txt)$/i.test(x.name));
    $("pending").textContent = pendingFiles.length
      ? `Đã chọn ${pendingFiles.length} file: ${pendingFiles.map(x => x.name).join(", ")}` : "Chưa chọn file hợp lệ (.csv hoặc .zip).";
    $("u_go").disabled = !pendingFiles.length;
  };
  inp.addEventListener("change", () => setFiles(inp.files));
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => setFiles(e.dataTransfer.files));
  $("u_go").addEventListener("click", uploadAll);
}
async function uploadAll() {
  $("u_go").disabled = true;
  const meta = {condition: $("u_cond").value, speed: $("u_speed").value, date: $("u_date").value,
                phone: $("u_phone").value.trim(), notes: $("u_notes").value.trim()};
  try { localStorage.setItem("detai8_phone", meta.phone); } catch (e) { /* bo qua */ }
  const log = $("u_log");
  log.innerHTML = "";
  let okN = 0;
  for (const file of pendingFiles) {
    const line = document.createElement("div");
    line.className = "note";
    line.textContent = `⏳ ${file.name}…`;
    log.appendChild(line);
    try {
      const r = await post("/api/upload?" + new URLSearchParams(meta), file,
                           {"X-Filename": encodeURIComponent(file.name), "Content-Type": "application/octet-stream"});
      const w = r.quality.warnings.length ? ` · ⚠ ${r.quality.warnings.join("; ")}` : "";
      line.innerHTML = `<span class="ok">✔</span> ${esc(file.name)} → <b>${esc(r.session_id)}</b> (${f(r.quality.fs, 0)} Hz, ${f(r.quality.duration, 0)} s${esc(w)})`;
      okN++;
    } catch (e) {
      line.innerHTML = `<span class="err">✘</span> ${esc(file.name)}: ${esc(e.message)}`;
    }
  }
  pendingFiles = [];
  toast(`Đã thêm ${okN} phiên`, okN ? "o" : "e");
  const keep = log.innerHTML;
  await Promise.all([loadSteps(), loadResults()]);
  await renderData($("tab"));
  $("u_log").innerHTML = keep;
}
async function deleteSession(id) {
  if (!confirm(`Xóa phiên ${id} khỏi manifest?\nFile được chuyển vào data/raw/_trash (khôi phục được).`)) return;
  try {
    await post("/api/delete?id=" + encodeURIComponent(id));
    toast(`Đã xóa phiên ${id}`, "o");
    await loadSteps();
    await renderData($("tab"));
  } catch (e) { toast(e.message, "e"); }
}
async function viewSession(id) {
  const v = $("viewer");
  v.innerHTML = '<p class="note">Đang tải…</p>';
  v.scrollIntoView({behavior: "smooth", block: "start"});
  let s;
  try { s = await api("/api/session?id=" + encodeURIComponent(id)); } catch (e) {
    v.innerHTML = `<div class="warn">${esc(e.message)}</div>`;
    return;
  }
  const row = s.session;
  v.innerHTML = `<h3>Phiên ${esc(id)} · ${esc(COND[row.condition] || row.condition)} · tốc độ ${esc(row.speed)}</h3>
    <div class="cards"><div class="kpi"><div class="v">${f(s.fs, 1)} Hz</div><div class="l">tần số lấy mẫu</div></div>
    <div class="kpi"><div class="v">${s.f_rot ? f(s.f_rot, 2) + " Hz" : "–"}</div><div class="l">tần số quay ước lượng${s.rpm ? ` ≈ ${Math.round(s.rpm)} vòng/phút` : ""}</div></div>
    <div class="kpi"><div class="v">${s.rms.map(x => f(x, 3)).join(" / ")}</div><div class="l">RMS x / y / z (m/s²)</div></div>
    <div class="kpi"><div class="v">${f(s.duration, 0)} s</div><div class="l">thời lượng</div></div></div>
    <div id="v_time"></div><div id="v_psd"></div>
    <p class="note">Trên: 10 giây đầu (sau khi bỏ 5 s đầu), đã trừ trung bình. Dưới: phổ Welch; vạch xám là các bậc k × f<sub>quay</sub>
    – mất cân bằng làm tăng bậc 1×, lỏng chân đế sinh nhiều bậc và bậc 0,5×, cọ xát làm tăng năng lượng dải rộng.</p>`;
  Charts.line($("v_time"), {series: ["x", "y", "z"].map(a => ({name: a, x: s.t, y: s[a], color: AX[a], width: 1})),
    xLabel: "thời gian (s)", yLabel: "gia tốc (m/s²)", height: 230});
  const vl = s.f_rot ? [0.5, 1, 2, 3, 4, 5, 6].map(k => ({x: k * s.f_rot, label: String(k).replace(".", ",") + "×", color: "#999", dash: "3 3", width: 1})) : [];
  Charts.line($("v_psd"), {series: ["x", "y", "z"].map(a => ({name: a, x: s.f, y: s.pxx[a], color: AX[a], width: 1})),
    logY: true, xLabel: "tần số (Hz)", yLabel: "PSD ((m/s²)²/Hz)", height: 250, vlines: vl});
}

/* ---------------------------------------------------------------- Giam sat T2/SPE */
function prettyFeature(n) {
  const axis = {x: "x", y: "y", z: "z", mag: "|a|"};
  const ax = a => (a ? ` (${axis[a] || a})` : "");
  let m;
  if ((m = n.match(/^order([\d.]+)_(\w+)$/))) return `biên độ bậc ${m[1].replace(".", ",")}×${ax(m[2])}`;
  if ((m = n.match(/^band\d+_(\d+)-(\d+)Hz(?:_(\w+))?$/))) return `năng lượng dải ${m[1]}–${m[2]} Hz${ax(m[3])}`;
  const base = {rms: "RMS", std: "độ lệch chuẩn", p2p: "đỉnh–đỉnh", kurt: "độ nhọn", crest: "hệ số đỉnh",
                shape: "hệ số hình dạng", fpeak: "tần số đỉnh", centroid: "trọng tâm phổ", nonharm: "năng lượng ngoài các bậc"};
  if ((m = n.match(/^([a-z0-9]+)(?:_(\w+))?$/)) && base[m[1]]) return base[m[1]] + ax(m[2]);
  return n;
}
async function renderMonitor(el) {
  const opt = await api("/api/monitor/options"), ph = opt.phone, cw = opt.cwru;
  const src = pendingMonitor || ph.length ? "phone" : (cw.available ? "cwru" : "phone");
  el.innerHTML = `<div class="form mon">
    <label>Nguồn dữ liệu<select id="m_src"><option value="phone">Điện thoại (data/manifest.csv)</option>
      <option value="cwru" ${cw.available ? "" : "disabled"}>CWRU – ổ lăn thật${cw.available ? "" : " (chưa tải)"}</option></select></label>
    <label class="m-phone">Phiên<select id="m_id">${ph.length ? ph.map(s => `<option value="${esc(s.session_id)}">${esc(s.session_id)} · ` +
      `${esc(COND[s.condition] || s.condition)} · tốc độ ${esc(s.speed)}</option>`).join("") : '<option value="">(chưa có phiên)</option>'}</select></label>
    <label class="m-phone">Đặc trưng<select id="m_kind"><option value="orders">theo bậc (khuyên dùng)</option><option value="bands">dải tần</option></select></label>
    <label class="m-cwru">Bản ghi lỗi CWRU<select id="m_fault">${cw.faults.map(n => `<option ${n === cw.default ? "selected" : ""}>${esc(n)}</option>`).join("")}</select></label>
    <button id="m_go">Phân tích</button></div>
    <p class="note">Mô hình PCA (cài đặt Phần A) học từ dữ liệu bình thường <b>khác</b> dữ liệu đang xem; ngưỡng là phân vị 99 % trên dữ liệu kiểm định;
    vùng đỏ là báo động (≥ 3 trong 5 cửa sổ liên tiếp vượt ngưỡng T² hoặc SPE). Với CWRU: tên dạng <code>1797_IR_7_DE48</code> = 1797 vòng/phút, lỗi vòng trong (IR)/bi (B)/vòng ngoài (OR), đường kính 0,007".</p>
    <div id="m_out"></div>`;
  const sync = () => {
    const c = $("m_src").value === "cwru";
    el.querySelectorAll(".m-phone").forEach(x => x.classList.toggle("hidden", c));
    el.querySelectorAll(".m-cwru").forEach(x => x.classList.toggle("hidden", !c));
  };
  $("m_src").value = src;
  sync();
  $("m_src").addEventListener("change", sync);
  if (pendingMonitor) { $("m_id").value = pendingMonitor; pendingMonitor = null; runMonitor(); }
}
async function runMonitor() {
  const out = $("m_out"), src = $("m_src").value;
  if (src === "phone" && !$("m_id").value) {
    out.innerHTML = '<div class="warn">Chưa có phiên điện thoại. Tải dữ liệu ở tab Dữ liệu điện thoại, hoặc chọn nguồn CWRU.</div>';
    return;
  }
  const q = src === "cwru" ? new URLSearchParams({source: "cwru", fault: $("m_fault").value})
                           : new URLSearchParams({source: "phone", id: $("m_id").value, kind: $("m_kind").value});
  out.innerHTML = '<p class="note">Đang tính… (lần đầu có thể mất vài giây)</p>';
  $("m_go").disabled = true;
  try { drawMonitor(out, await api("/api/monitor?" + q)); } catch (e) { out.innerHTML = `<div class="warn">${esc(e.message)}</div>`; }
  finally { $("m_go").disabled = false; }
}
function alarmBands(m) {
  const b = [];
  let s = null;
  m.alarm.forEach((a, i) => {
    const t = m.time[i];
    if (a && s === null) s = t - m.hop / 2;
    if (!a && s !== null) { b.push({x0: s, x1: t - m.hop / 2}); s = null; }
  });
  if (s !== null) b.push({x0: s, x1: m.time[m.time.length - 1] + m.hop / 2});
  return b;
}
function bars(list, color) {
  const mx = Math.max(...list.map(c => c.share), 1e-12);
  return `<div class="bars">${list.map(c => `<div class="b"><span>${esc(prettyFeature(c.name))}</span><div class="track">` +
    `<div class="fill" style="width:${(100 * c.share / mx).toFixed(1)}%;background:${color}"></div></div><span>${f(100 * c.share, 1)} %</span></div>`).join("")}</div>`;
}
function drawMonitor(out, m) {
  const cw = m.source === "cwru", fault = cw || m.session.condition !== "normal";
  const title = cw ? `CWRU · ${esc(m.fault)} (${m.rpm} vòng/phút): đoạn bình thường → đoạn lỗi`
    : `Phiên ${esc(m.session.session_id)} · ${esc(COND[m.session.condition] || m.session.condition)} · tốc độ ${esc(m.session.speed)} · đặc trưng ${m.kind === "orders" ? "theo bậc" : "dải tần"}`;
  const k = [[`${m.k}`, `thành phần chính (giải thích ${f(100 * m.explained, 1)} % phương sai)`],
             [`${m.n_fit}`, cw ? "cửa sổ huấn luyện (3 khối × 4 mức tải)" : `cửa sổ huấn luyện (${m.fit_sessions.length} phiên normal; kiểm định: ${m.val_sessions.join(", ")})`]];
  if (cw) {
    k.push([pct1(m.rate_before), "cửa sổ vượt ngưỡng ở đoạn bình thường (báo động giả)", m.rate_before > 0.05 ? "bad" : "good"]);
    k.push([pct1(m.rate_after), "cửa sổ vượt ngưỡng ở đoạn lỗi (phát hiện)", m.rate_after >= 0.9 ? "good" : "bad"]);
    k.push([m.first_alarm_s != null ? `${f(m.first_alarm_s - m.change_at, 2)} s` : "không báo động", "từ lúc chuyển sang lỗi đến báo động (luật 3/5)"]);
  } else if (fault) {
    k.push([pct1(m.rate_after), "cửa sổ vượt ngưỡng (tỷ lệ phát hiện)", m.rate_after >= 0.8 ? "good" : "bad"]);
    k.push([m.first_alarm_s != null ? `${f(m.first_alarm_s, 1)} s` : "không báo động", "thời điểm báo động đầu tiên (luật 3/5)"]);
  } else {
    k.push([pct1(m.rate_after), "cửa sổ vượt ngưỡng (báo động giả, mục tiêu ≈ 1 %)", m.rate_after > 0.05 ? "bad" : "good"]);
    k.push([pct1(m.alarm_after), "thời gian ở trạng thái báo động (luật 3/5)", m.alarm_after > 0 ? "bad" : "good"]);
  }
  const nT = m.over_t2, nS = m.over_spe;
  const verdict = !(nT + nS) ? "Không cửa sổ nào vượt ngưỡng."
    : nT === nS ? `Cả T² và SPE cùng vượt ngưỡng ở ${nT} cửa sổ: dữ liệu vừa lệch về biên độ trong không gian con đã học, vừa có cấu trúc rung mới.`
    : nT > nS ? `T² vượt ngưỡng nhiều hơn (${nT} so với ${nS} cửa sổ SPE): chủ yếu là <b>biên độ các mẫu rung đã học thay đổi</b> (nằm trong không gian con PCA).`
    : `SPE vượt ngưỡng nhiều hơn (${nS} so với ${nT} cửa sổ T²): chủ yếu là <b>cấu trúc rung mới</b> nằm ngoài không gian con PCA.`;
  const caution = m.warning ? `<div class="warn">⚠ Kết quả chưa tin cậy: ${esc(m.warning)}. Ghi thêm phiên bình thường (mục tiêu 6 phiên mỗi tốc độ) để ngưỡng ổn định.</div>` : "";
  out.innerHTML = `<h3>${title}</h3>${caution}<div class="cards">${k.map(([v, l, c]) => `<div class="kpi ${c || ""}"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("")}</div>
    <div id="m_t2"></div><div id="m_spe"></div>
    <p class="note">${verdict} Nét đứt đỏ: ngưỡng thực nghiệm; chấm xám: giới hạn lý thuyết (F cho T², Jackson–Mudholkar cho SPE)${cw ? "; vạch đen: thời điểm chuyển sang bản ghi lỗi" : ""}.</p>
    <h3>Đặc trưng gây lệch tại cửa sổ lệch nhất (t = ${f(m.worst_time, 2)} s)</h3>
    <div class="grid2"><div><b>Đóng góp vào T²</b> <span class="note">(T² = ${f(m.worst_t2_ratio, 1)} × ngưỡng; các phần cộng lại bằng T²)</span>${bars(m.contrib_t2, "#1f4e79")}</div>
    <div><b>Đóng góp vào SPE</b> <span class="note">(SPE = ${f(m.worst_spe_ratio, 1)} × ngưỡng; các phần cộng lại bằng SPE)</span>${bars(m.contrib_spe, "#7b1fa2")}</div></div>`;
  const bands = alarmBands(m), vl = cw ? [{x: m.change_at, label: "bắt đầu lỗi", color: "#000"}] : [];
  Charts.line($("m_t2"), {series: [{name: "T²", x: m.time, y: m.t2, color: "#1f4e79", width: 1.6}], logY: true, height: 230,
    xLabel: "thời gian (s)", yLabel: "T² Hotelling", bands, vlines: vl,
    hlines: [{y: m.t2_thr, label: "ngưỡng thực nghiệm", color: "#c62828"}, {y: m.t2_F, label: "giới hạn F", color: "#888", dash: "2 3", left: true}]});
  Charts.line($("m_spe"), {series: [{name: "SPE", x: m.time, y: m.spe, color: "#7b1fa2", width: 1.6}], logY: true, height: 230,
    xLabel: "thời gian (s)", yLabel: "SPE (thống kê Q)", bands, vlines: vl,
    hlines: [{y: m.spe_thr, label: "ngưỡng thực nghiệm", color: "#c62828"}, {y: m.spe_JM, label: "Jackson–Mudholkar", color: "#888", dash: "2 3", left: true}]});
}

/* ---------------------------------------------------------------- cac tab ket qua */
function renderA(el) {
  const fd = R.results.figures_data || {};
  let h = `<div class="figs">${["a1_stability", "a3_linear_ae", "b5_power", "b6_qq"].map(fig).join("")}</div>`;
  if (fd.a4_far) {
    h += `<h3>Tỷ lệ báo động giả của các giới hạn kiểm soát (%) – dữ liệu Gauss, 20 lần lặp</h3><table><tr><th>n huấn luyện</th><th>α</th>` +
      `<th>T², χ²</th><th>T², F</th><th>SPE, Jackson–Mudholkar</th><th>SPE, Box</th></tr>`;
    for (const n in fd.a4_far) for (const a in fd.a4_far[n]) {
      const r = fd.a4_far[n][a];
      h += `<tr><td>${n}</td><td>${a.replace(".", ",")}</td>${["chi2", "F", "jm", "box"].map(x => `<td>${pct(r[x])}</td>`).join("")}</tr>`;
    }
    h += `</table>`;
  }
  el.innerHTML = h || '<div class="warn">Chưa có hình. Chạy bước "Sinh hình".</div>';
}
function renderC(el) {
  let h = `<div class="figs">${["c3_jl", "c4_svd"].map(fig).join("")}</div>`;
  for (const k in R.texts) h += `<h3>${esc(k)}</h3><pre class="txt">${esc(R.texts[k])}</pre>`;
  el.innerHTML = h;
}
function renderCwru(el) {
  const c = R.results.cwru;
  if (!c) { el.innerHTML = '<div class="warn">Chưa có kết quả CWRU. Chạy "Tải dữ liệu CWRU" rồi "Kiểm định ngoài CWRU".</div>'; return; }
  let h = `<p class="note">${c.meta.n_fault_files} bản ghi lỗi DE48; mỗi bản ghi bình thường được cắt thành 5 khối thời gian ` +
    `(3 huấn luyện, 1 kiểm định, 1 kiểm tra). Ô xanh: tốt nhất trong cột. Cập nhật: ${when(R.mtimes.cwru)}.</p>`;
  h += `<h3>48 kHz (tần số gốc)</h3>${detTable(c.fs48000_blocks, COLS_C)}<h3>200 Hz (mức điện thoại)</h3>${detTable(c.fs200_blocks, COLS_C)}`;
  const lolo = c.fs48000_leave_one_load_out, rec = c.fs48000_leave_one_load_out_recal || {};
  if (lolo) {
    h += `<h3>Bỏ-một-mức-tải (PCA T²+SPE)</h3><table><tr><th>Mức tải kiểm tra</th><th>AUC</th><th>Báo động giả – ngưỡng cũ</th>` +
      `<th>Báo động giả – hiệu chỉnh lại</th><th>Phát hiện – hiệu chỉnh lại</th></tr>`;
    for (const key in lolo) {
      const a = lolo[key].pca_comb, b = rec[key] && rec[key].pca_comb;
      h += `<tr><td>${key} vòng/phút</td><td>${pm(a.auc)}</td><td>${pct(a.far)}</td><td>${b ? pct(b.far) : "–"}</td><td>${b ? pct(b.dr) : "–"}</td></tr>`;
    }
    h += `</table>`;
  }
  el.innerHTML = h + `<div class="figs">${["cwru_fs", "cwru_spectra", "cwru_monitor"].map(fig).join("")}</div>`;
}
function renderD(el) {
  const r = R.results;
  let h = "";
  if (!r.phone_orders && !r.phone_bands) {
    h += `<div class="warn"><b>Chưa có kết quả trên dữ liệu điện thoại.</b> Tải dữ liệu lên ở tab Dữ liệu điện thoại, rồi chạy bước ` +
      `"Phần D – dữ liệu điện thoại". <button class="ghost small" data-go="dulieu">Mở tab Dữ liệu</button></div>`;
  }
  if (r.phone_bands || r.phone_orders) {
    h += `<p class="note">Đơn vị % trừ AUC; trung bình ± độ lệch chuẩn qua 5 hạt giống. <b>Phiên BT bị báo</b>: tỷ lệ phiên bình thường có ` +
      `cảnh báo 3-trong-5. <b>Lỗi cùng f_r</b>: tỷ lệ phát hiện trên phiên lỗi có tần số quay trùng (≤ 0,3 Hz) một phiên bình thường ` +
      `trong tập huấn luyện. Dòng <i>Chỉ f_r</i> là đối chứng chỉ biết tốc độ quay: nếu nó cũng "phát hiện" tốt thì kết quả bị ` +
      `nhiễu bởi tốc độ. Ô xanh: tốt nhất trong cột.</p>`;
  }
  for (const fk of ["bands", "orders"]) {
    const d = r["phone_" + fk];
    if (!d) continue;
    const meta = d.meta || {};
    h += `<h3>Đặc trưng ${fk === "orders" ? "theo bậc" : "dải tần"} – chia theo phiên <span class="badge">${meta.n_sessions} phiên · ` +
      `${meta.n_windows} cửa sổ · fs ${f(meta.fs, 0)} Hz · ${when(R.mtimes["phone_" + fk])}</span></h3>` + detTable(d.session, COLS_D);
    if (d.speed && Object.keys(d.speed).length) {
      h += `<h3>Bỏ-một-tốc-độ – ngưỡng từ các tốc độ khác</h3>${detTable(d.speed, COLS_S)}`;
      if (d.speed_recal && Object.keys(d.speed_recal).length)
        h += `<h3>Bỏ-một-tốc-độ – ngưỡng hiệu chỉnh lại trên 1 phiên bình thường của tốc độ mới</h3>${detTable(d.speed_recal, COLS_S)}`;
    } else h += '<p class="note">Chưa đủ dữ liệu ở ≥ 2 tốc độ để đánh giá bỏ-một-tốc-độ.</p>';
  }
  h += `<div class="figs">${["phone_overview", "phone_spectra", "phone_alarms_bands", "phone_monitor"].map(fig).join("")}</div>`;
  if (r.demo_orders) h += `<h3>Demo mô phỏng – chỉ để kiểm thử quy trình, KHÔNG đưa vào báo cáo</h3>${detTable(r.demo_orders.session, COLS_D)}`;
  el.innerHTML = h;
}
function renderPdf(el) {
  el.innerHTML = R.pdf
    ? `<p class="note">Cập nhật: ${when(R.pdf_mtime)} · <a href="/files/latex/main.pdf?t=${R.pdf_mtime}" target="_blank">mở trong tab mới</a></p>` +
      `<iframe src="/files/latex/main.pdf?t=${R.pdf_mtime}" style="width:100%;height:80vh;border:1px solid #dde3ea" title="Báo cáo"></iframe>`
    : '<div class="warn">Chưa có reports/latex/main.pdf. Chạy "Biên dịch PDF" (cần MiKTeX) hoặc dùng Overleaf.</div>';
}

/* ---------------------------------------------------------------- khoi dong */
(async function init() {
  try { await Promise.all([loadSteps(), loadResults(), loadData()]); }
  catch (e) { toast("Không kết nối được máy chủ: " + e.message, "e"); return; }
  await drawTab();
  await status();
})();

"use strict";
/* Bieu do duong SVG tu viet (khong can thu vien ngoai, chay duoc khi khong co Internet). */
const Charts = (() => {
  const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const SUP = {"-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹"};
  const sup = n => String(n).split("").map(c => SUP[c] || c).join("");

  function nice(min, max, n) {
    const raw = (max - min) / n, mag = Math.pow(10, Math.floor(Math.log10(raw))), r = raw / mag;
    const step = (r >= 7.5 ? 10 : r >= 3.5 ? 5 : r >= 1.5 ? 2 : 1) * mag;
    const out = [];
    for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return out;
  }

  function fmt(v) {
    const a = Math.abs(v);
    if (a === 0) return "0";
    if (a >= 1e5 || a < 1e-2) {
      const e = Math.floor(Math.log10(a)), m = v / Math.pow(10, e);
      return (Math.abs(m - 1) < 1e-9 ? "" : String(+m.toFixed(1)).replace(".", ",") + "·") + "10" + sup(e);
    }
    return (+v.toPrecision(4)).toLocaleString("vi-VN");
  }

  /* o = {series:[{name,x,y,color,width}], logY, xLabel, yLabel, height,
          hlines:[{y,label,color,dash}], vlines:[{x,label,color,dash,width}], bands:[{x0,x1,color}]} */
  function line(el, o) {
    const W = 860, H = o.height || 260, legend = o.series.length > 1;
    const m = {l: 66, r: 18, t: legend ? 26 : 12, b: 40}, pw = W - m.l - m.r, ph = H - m.t - m.b;
    const ty = v => (o.logY ? Math.log10(v) : v);
    const ok = (x, y) => isFinite(x) && isFinite(y) && (!o.logY || y > 0);
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    for (const s of o.series) for (let i = 0; i < s.x.length; i++) {
      const x = s.x[i], y = s.y[i];
      if (!ok(x, y)) continue;
      if (x < xmin) xmin = x; if (x > xmax) xmax = x;
      const t = ty(y); if (t < ymin) ymin = t; if (t > ymax) ymax = t;
    }
    for (const h of o.hlines || []) if (ok(0, h.y)) { const t = ty(h.y); ymin = Math.min(ymin, t); ymax = Math.max(ymax, t); }
    if (!isFinite(xmin)) { el.innerHTML = '<p class="note">Không có dữ liệu để vẽ.</p>'; return; }
    if (xmax === xmin) { xmin -= 0.5; xmax += 0.5; }
    if (ymax === ymin) { ymin -= 0.5; ymax += 0.5; }
    const pad = (ymax - ymin) * 0.06; ymin -= pad; ymax += pad;
    const sx = x => m.l + (x - xmin) / (xmax - xmin) * pw, sy = t => m.t + ph - (t - ymin) / (ymax - ymin) * ph;

    let grid = "";
    let yt;
    let ylab = t => fmt(t);
    if (o.logY) {
      yt = [];
      const a = Math.ceil(ymin), b = Math.floor(ymax), st = Math.max(1, Math.ceil((b - a + 1) / 6));
      for (let e = a; e <= b; e += st) yt.push(e);
      if (yt.length < 3) {            // khoang hep: them vach 2x va 5x de doc duoc gia tri
        yt = [];
        for (let e = Math.floor(ymin); e <= Math.ceil(ymax); e++)
          for (const k of [1, 2, 5]) { const t = e + Math.log10(k); if (t >= ymin && t <= ymax) yt.push(t); }
        ylab = t => fmt(Math.pow(10, t));
      } else ylab = t => "10" + sup(t);
    } else yt = nice(ymin, ymax, 5).filter(v => v >= ymin && v <= ymax);
    for (const t of yt) {
      const y = sy(t).toFixed(1);
      grid += `<line x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}" class="grid"/>` +
              `<text x="${m.l - 6}" y="${+y + 4}" class="tick" text-anchor="end">${ylab(t)}</text>`;
    }
    for (const v of nice(xmin, xmax, 7).filter(v => v >= xmin && v <= xmax)) {
      const x = sx(v).toFixed(1);
      grid += `<line x1="${x}" x2="${x}" y1="${m.t}" y2="${m.t + ph}" class="grid"/>` +
              `<text x="${x}" y="${m.t + ph + 16}" class="tick" text-anchor="middle">${fmt(v)}</text>`;
    }
    let bands = "";
    for (const b of o.bands || []) {
      const x0 = sx(Math.max(b.x0, xmin)), x1 = sx(Math.min(b.x1, xmax));
      if (x1 > x0) bands += `<rect x="${x0.toFixed(1)}" y="${m.t}" width="${(x1 - x0).toFixed(1)}" height="${ph}" fill="${b.color || "rgba(198,40,40,.12)"}"/>`;
    }
    let paths = "";
    for (const s of o.series) {
      let d = "", pen = false;
      for (let i = 0; i < s.x.length; i++) {
        if (!ok(s.x[i], s.y[i])) { pen = false; continue; }
        d += (pen ? "L" : "M") + sx(s.x[i]).toFixed(1) + " " + sy(ty(s.y[i])).toFixed(1);
        pen = true;
      }
      paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 1.4}" stroke-linejoin="round"/>`;
    }
    let marks = "";
    for (const h of o.hlines || []) {
      if (!ok(0, h.y)) continue;
      const y = sy(ty(h.y)).toFixed(1);
      marks += `<line x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}" stroke="${h.color}" stroke-dasharray="${h.dash || "6 4"}" stroke-width="1.3"/>`;
      if (h.label) marks += `<text x="${h.left ? m.l + 4 : W - m.r - 4}" y="${y - 4}" class="lbl" text-anchor="${h.left ? "start" : "end"}" fill="${h.color}">${esc(h.label)}</text>`;
    }
    for (const v of o.vlines || []) {
      if (v.x < xmin || v.x > xmax) continue;
      const x = sx(v.x).toFixed(1);
      marks += `<line x1="${x}" x2="${x}" y1="${m.t}" y2="${m.t + ph}" stroke="${v.color || "#333"}" stroke-dasharray="${v.dash || ""}" stroke-width="${v.width || 1.2}"/>`;
      if (v.label) marks += `<text x="${+x + 3}" y="${m.t + 12}" class="lbl" fill="${v.color || "#333"}">${esc(v.label)}</text>`;
    }
    let leg = "", lx = m.l;
    if (legend) for (const s of o.series) {
      leg += `<rect x="${lx}" y="9" width="16" height="3" fill="${s.color}"/><text x="${lx + 20}" y="14" class="leg">${esc(s.name)}</text>`;
      lx += 34 + 7 * String(s.name).length;
    }
    const id = "clip" + Math.random().toString(36).slice(2, 9);
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="${esc(o.yLabel || "")}">` +
      `<defs><clipPath id="${id}"><rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}"/></clipPath></defs>` +
      grid + `<g clip-path="url(#${id})">${bands}${paths}${marks}</g>` +
      `<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="none" class="frame"/>` +
      `<text x="${m.l + pw / 2}" y="${H - 6}" class="axl" text-anchor="middle">${esc(o.xLabel || "")}</text>` +
      `<text transform="translate(15 ${m.t + ph / 2}) rotate(-90)" class="axl" text-anchor="middle">${esc(o.yLabel || "")}</text>` +
      leg + `</svg>`;
  }

  return {line, fmt};
})();

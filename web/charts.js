// Bayesian Earnings Casino - small SVG/canvas chart kit (no dependencies).
// Conventions (dataviz reference): 2px lines, thin bars with a 2px surface gap and rounded data ends, recessive
// grid and axes, hover tooltips on every mark, legends for >= 2 series, colours from CSS custom properties
// (--s1..--s8 categorical, sequential blue ramp, blue/red diverging around a grey midpoint).
// @ts-check
(function (root) {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  const color = (k) => `var(--s${k})`;

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, String(v));
    if (parent) parent.appendChild(e);
    return e;
  }
  function niceTicks(lo, hi, n = 5) {
    if (!(hi > lo)) { hi = lo + 1; }
    const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0) || 10 * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12 * span; v += step) out.push(+v.toPrecision(12));
    return out;
  }
  function frame(host, opts) {
    host.innerHTML = "";
    host.classList.add("bec-chart");
    const W = opts.width || host.clientWidth || 560, H = opts.height || 240;
    const m = Object.assign({ t: 14, r: 14, b: 34, l: 54 }, opts.margin || {});
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", height: H, role: "img",
                            "aria-label": opts.label || "chart" }, host);
    const tip = document.createElement("div");
    tip.className = "bec-tip";
    host.appendChild(tip);
    return { svg, tip, W, H, m, iw: W - m.l - m.r, ih: H - m.t - m.b };
  }
  function axes(f, xs, ys, opts) {
    const { svg, m, iw, ih } = f;
    const g = el("g", { class: "bec-axes" }, svg);
    (opts.yticks || niceTicks(ys.lo, ys.hi, 4)).forEach(v => {
      const y = m.t + ih - (v - ys.lo) / (ys.hi - ys.lo) * ih;
      if (y < m.t - 0.5 || y > m.t + ih + 0.5) return;
      el("line", { x1: m.l, x2: m.l + iw, y1: y, y2: y, class: "bec-grid" }, g);
      const t = el("text", { x: m.l - 6, y: y + 4, "text-anchor": "end", class: "bec-tick" }, g);
      t.textContent = (opts.yfmt || String)(v);
    });
    // at most one tick per 56 px, so labels do not collide on narrow screens
    (opts.xticks || niceTicks(xs.lo, xs.hi, Math.max(2, Math.min(opts.nx || 5, Math.floor(iw / 56))))).forEach(v => {
      const x = m.l + (v - xs.lo) / (xs.hi - xs.lo) * iw;
      if (x < m.l - 0.5 || x > m.l + iw + 0.5) return;
      el("line", { x1: x, x2: x, y1: m.t + ih, y2: m.t + ih + 4, class: "bec-axis" }, g);
      const t = el("text", { x, y: m.t + ih + 17, "text-anchor": "middle", class: "bec-tick" }, g);
      t.textContent = (opts.xfmt || String)(v);
    });
    el("line", { x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, class: "bec-axis" }, g);
    if (opts.xlabel) { const t = el("text", { x: m.l + iw / 2, y: f.H - 3, "text-anchor": "middle", class: "bec-axlabel" }, g); t.textContent = opts.xlabel; }
    if (opts.ylabel) { const t = el("text", { x: 12, y: m.t + ih / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${m.t + ih / 2})`, class: "bec-axlabel" }, g); t.textContent = opts.ylabel; }
  }
  function showTip(f, html, x, y) {
    f.tip.innerHTML = html;
    f.tip.style.display = "block";
    const host = f.tip.parentElement;
    const bw = host.clientWidth, tw = f.tip.offsetWidth;
    const scale = (host.clientWidth || f.W) / f.W;
    let left = x * scale + 12;
    if (left + tw > bw) left = x * scale - tw - 12;
    f.tip.style.left = `${Math.max(0, left)}px`;
    f.tip.style.top = `${Math.max(0, y * scale - 10)}px`;
  }
  function hideTip(f) { f.tip.style.display = "none"; }
  function legend(host, items) {
    const lg = document.createElement("div");
    lg.className = "bec-legend";
    items.forEach(it => {
      const s = document.createElement("span");
      s.innerHTML = `<i style="background:${it.color}${it.dash ? ";background:repeating-linear-gradient(90deg," + it.color + " 0 4px,transparent 4px 7px)" : ""}"></i>${it.name}`;
      lg.appendChild(s);
    });
    host.insertBefore(lg, host.firstChild);
  }

  /** Histogram with optional vertical markers (expectations) and a shaded region above a threshold. */
  function histogram(host, o) {
    const f = frame(host, o);
    const { edges, counts } = o;
    const total = counts.reduce((a, b) => a + b, 0) || 1;
    const xs = { lo: edges[0], hi: edges[edges.length - 1] };
    const ymax = Math.max(...counts) / total * 1.08;
    const ys = { lo: 0, hi: ymax || 1 };
    axes(f, xs, ys, { xfmt: o.xfmt, yfmt: v => (v * 100).toFixed(0) + "%", xlabel: o.xlabel, nx: 5 });
    const { svg, m, iw, ih } = f;
    const bw = iw / counts.length;
    counts.forEach((c, i) => {
      const x0 = edges[i], x1 = edges[i + 1];
      const h = c / total / ys.hi * ih;
      const above = o.shadeAbove !== undefined && (x0 + x1) / 2 > o.shadeAbove;
      const r = el("rect", { x: m.l + i * bw + 1, y: m.t + ih - h, width: Math.max(bw - 2, 1), height: Math.max(h, 0),
                             rx: Math.min(2, bw / 4), fill: above ? (o.colorAbove || color(1)) : (o.color || "var(--bec-muted-fill)") }, svg);
      const hit = el("rect", { x: m.l + i * bw, y: m.t, width: bw, height: ih, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", () => showTip(f, `<b>${(o.xfmt || String)(x0)} to ${(o.xfmt || String)(x1)}</b><br>${(c / total * 100).toFixed(1)}% of scenarios`, m.l + i * bw, m.t + ih - h));
      hit.addEventListener("mouseleave", () => hideTip(f));
      void r;
    });
    (o.markers || []).forEach((mk, j) => {
      if (mk.x < xs.lo || mk.x > xs.hi) return;
      const x = m.l + (mk.x - xs.lo) / (xs.hi - xs.lo) * iw;
      el("line", { x1: x, x2: x, y1: m.t, y2: m.t + ih, class: "bec-marker", "stroke-dasharray": mk.dash ? "4 3" : "none" }, svg);
      const t = el("text", { x: x + 4, y: m.t + 11 + j * 13, class: "bec-markerlabel" }, svg);
      t.textContent = mk.label;
    });
  }

  /** Line chart with optional uncertainty band and crosshair tooltip. series: [{name, x, y, color, dash}] */
  function line(host, o) {
    const f = frame(host, o);
    const xsAll = o.series.flatMap(s => s.x), ysAll = o.series.flatMap(s => s.y).concat(o.band ? o.band.lo.concat(o.band.hi) : []);
    const xs = { lo: o.xmin ?? Math.min(...xsAll), hi: o.xmax ?? Math.max(...xsAll) };
    let ylo = o.ymin ?? Math.min(...ysAll.filter(Number.isFinite)), yhi = o.ymax ?? Math.max(...ysAll.filter(Number.isFinite));
    if (o.zero) { ylo = Math.min(ylo, 0); yhi = Math.max(yhi, 0); }
    const pad = (yhi - ylo) * 0.06 || 1;
    const ys = { lo: o.ymin ?? ylo - pad, hi: o.ymax ?? yhi + pad };
    axes(f, xs, ys, o);
    const { svg, m, iw, ih } = f;
    const X = v => m.l + (v - xs.lo) / (xs.hi - xs.lo) * iw, Y = v => m.t + ih - (v - ys.lo) / (ys.hi - ys.lo) * ih;
    if (o.band) {
      const pts = o.band.x.map((x, i) => `${X(x)},${Y(o.band.hi[i])}`).concat(o.band.x.slice().reverse().map((x, i) => `${X(x)},${Y(o.band.lo[o.band.lo.length - 1 - i])}`));
      el("polygon", { points: pts.join(" "), fill: o.band.color || color(1), opacity: 0.15 }, svg);
    }
    if (o.zero && ys.lo < 0 && ys.hi > 0) el("line", { x1: m.l, x2: m.l + iw, y1: Y(0), y2: Y(0), class: "bec-axis" }, svg);
    if (o.diagonal) el("line", { x1: X(xs.lo), y1: Y(xs.lo), x2: X(xs.hi), y2: Y(xs.hi), class: "bec-diag" }, svg);
    o.series.forEach((s, k) => {
      const d = s.x.map((x, i) => (Number.isFinite(s.y[i]) ? `${i === 0 ? "M" : "L"}${X(x).toFixed(1)},${Y(s.y[i]).toFixed(1)}` : "")).join("");
      el("path", { d, fill: "none", stroke: s.color || color(k + 1), "stroke-width": 2, "stroke-dasharray": s.dash ? "5 4" : "none",
                   "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
      if (s.points) s.x.forEach((x, i) => el("circle", { cx: X(x), cy: Y(s.y[i]), r: 4, fill: s.color || color(k + 1), stroke: "var(--bec-surface)", "stroke-width": 2 }, svg));
    });
    const cross = el("line", { y1: m.t, y2: m.t + ih, class: "bec-cross", visibility: "hidden" }, svg);
    const hit = el("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", ev => {
      const r = svg.getBoundingClientRect();
      const px = (ev.clientX - r.left) / r.width * f.W;
      const xv = xs.lo + (px - m.l) / iw * (xs.hi - xs.lo);
      const s0 = o.series[0];
      let best = 0;
      s0.x.forEach((x, i) => { if (Math.abs(x - xv) < Math.abs(s0.x[best] - xv)) best = i; });
      cross.setAttribute("x1", X(s0.x[best])); cross.setAttribute("x2", X(s0.x[best])); cross.setAttribute("visibility", "visible");
      const rows = o.series.map(s => `<span class="bec-swatch" style="background:${s.color}"></span>${s.name}: <b>${(o.yfmt || String)(s.y[best])}</b>`).join("<br>");
      showTip(f, `<b>${(o.xfmt || String)(s0.x[best])}</b><br>${rows}`, X(s0.x[best]), m.t + 10);
    });
    hit.addEventListener("mouseleave", () => { hideTip(f); cross.setAttribute("visibility", "hidden"); });
    if (o.series.length > 1 || o.legend) legend(host, o.series.map((s, k) => ({ name: s.name, color: s.color || color(k + 1), dash: s.dash })));
  }

  /** Horizontal bars (two-sided when values cross zero): rows [{label, value, color, note}] */
  function hbars(host, o) {
    const rows = o.rows;
    const H = o.height || Math.max(90, rows.length * 26 + 44);
    const f = frame(host, Object.assign({}, o, { height: H, margin: Object.assign({ l: o.labelWidth || 130, r: 24, t: 10, b: 30 }, o.margin || {}) }));
    const vals = rows.flatMap(r => [r.value, r.lo ?? r.value, r.hi ?? r.value]);
    let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
    if (o.xmin !== undefined) lo = o.xmin;
    if (o.xmax !== undefined) hi = o.xmax;
    const pad = (hi - lo) * 0.05 || 1;
    const xs = { lo: lo - (lo < 0 ? pad : 0), hi: hi + pad };
    const { svg, m, iw, ih } = f;
    axes(f, xs, { lo: 0, hi: 1 }, { xfmt: o.fmt, yticks: [], xlabel: o.xlabel });
    const X = v => m.l + (v - xs.lo) / (xs.hi - xs.lo) * iw;
    const bh = Math.min(16, ih / rows.length - 6);
    el("line", { x1: X(0), x2: X(0), y1: m.t, y2: m.t + ih, class: "bec-axis" }, svg);
    rows.forEach((r, i) => {
      const yc = m.t + (i + 0.5) * ih / rows.length;
      const x0 = X(Math.min(0, r.value)), x1 = X(Math.max(0, r.value));
      el("rect", { x: x0, y: yc - bh / 2, width: Math.max(x1 - x0, 1), height: bh, rx: 2, fill: r.color || color(1) }, svg);
      if (r.lo !== undefined) el("line", { x1: X(r.lo), x2: X(r.hi), y1: yc, y2: yc, class: "bec-whisker" }, svg);
      const t = el("text", { x: m.l - 8, y: yc + 4, "text-anchor": "end", class: "bec-barlabel" }, svg);
      t.textContent = r.label;
      const hit = el("rect", { x: m.l, y: yc - ih / rows.length / 2, width: iw, height: ih / rows.length, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", () => showTip(f, `<b>${r.label}</b><br>${(o.fmt || String)(r.value)}${r.note ? "<br>" + r.note : ""}`, X(r.value), yc));
      hit.addEventListener("mouseleave", () => hideTip(f));
    });
  }

  /** Reliability diagram: series [{name, color, rows: [{p_mean, obs_rate, obs_lo, obs_hi, n}]}] */
  function reliability(host, o) {
    const pts = o.series.flatMap(s => s.rows.flatMap(r => [r.p_mean, r.obs_rate]));
    const lo = Math.max(0, Math.floor((Math.min(...pts) - 0.05) * 10) / 10), hi = Math.min(1, Math.ceil((Math.max(...pts) + 0.05) * 10) / 10);
    const f = frame(host, Object.assign({ height: 300 }, o));
    const xs = { lo, hi }, ys = { lo, hi };
    axes(f, xs, ys, { xfmt: v => (v * 100).toFixed(0) + "%", yfmt: v => (v * 100).toFixed(0) + "%", xlabel: "forecast probability (bin mean)", ylabel: "observed frequency" });
    const { svg, m, iw, ih } = f;
    const X = v => m.l + (v - lo) / (hi - lo) * iw, Y = v => m.t + ih - (v - lo) / (hi - lo) * ih;
    el("line", { x1: X(lo), y1: Y(lo), x2: X(hi), y2: Y(hi), class: "bec-diag" }, svg);
    o.series.forEach((s, k) => {
      const c = s.color || color(k + 1);
      const d = s.rows.map((r, i) => `${i ? "L" : "M"}${X(r.p_mean)},${Y(r.obs_rate)}`).join("");
      el("path", { d, fill: "none", stroke: c, "stroke-width": 2 }, svg);
      s.rows.forEach(r => {
        el("line", { x1: X(r.p_mean), x2: X(r.p_mean), y1: Y(r.obs_lo), y2: Y(r.obs_hi), stroke: c, "stroke-width": 1.5, opacity: 0.6 }, svg);
        const dot = el("circle", { cx: X(r.p_mean), cy: Y(r.obs_rate), r: 4.5, fill: c, stroke: "var(--bec-surface)", "stroke-width": 2 }, svg);
        dot.addEventListener("mousemove", () => showTip(f, `<b>${s.name}</b><br>forecast ${(r.p_mean * 100).toFixed(1)}%<br>observed ${(r.obs_rate * 100).toFixed(1)}% (${(r.obs_lo * 100).toFixed(1)}-${(r.obs_hi * 100).toFixed(1)}%)<br>${r.n} events`, X(r.p_mean), Y(r.obs_rate)));
        dot.addEventListener("mouseleave", () => hideTip(f));
      });
    });
    legend(host, o.series.map((s, k) => ({ name: s.name, color: s.color || color(k + 1) })));
  }

  /** Grouped vertical bars by category: cats [..], series [{name, values, color}] */
  function vbars(host, o) {
    const f = frame(host, o);
    const all = o.series.flatMap(s => s.values).filter(Number.isFinite);
    const ys = { lo: o.ymin ?? Math.min(0, ...all), hi: o.ymax ?? Math.max(...all) * 1.08 };
    const xs = { lo: 0, hi: o.cats.length };
    axes(f, xs, ys, { yfmt: o.yfmt, xticks: [], ylabel: o.ylabel });
    const { svg, m, iw, ih } = f;
    const gw = iw / o.cats.length, k = o.series.length, bw = Math.min(22, (gw - 6) / k);
    const Y = v => m.t + ih - (v - ys.lo) / (ys.hi - ys.lo) * ih;
    const ticks = [];
    o.cats.forEach((c, i) => {
      const t = el("text", { x: m.l + (i + 0.5) * gw, y: m.t + ih + 16, "text-anchor": "middle", class: "bec-tick" }, svg);
      t.textContent = c;
      ticks.push(t);
      o.series.forEach((s, j) => {
        const v = s.values[i];
        if (!Number.isFinite(v)) return;
        const x = m.l + i * gw + (gw - k * bw) / 2 + j * bw;
        const y0 = Y(Math.max(0, ys.lo)), y1 = Y(v);
        el("rect", { x: x + 1, y: Math.min(y0, y1), width: bw - 2, height: Math.max(Math.abs(y1 - y0), 1), rx: 2, fill: s.color || color(j + 1) }, svg);
        const hit = el("rect", { x, y: m.t, width: bw, height: ih, fill: "transparent" }, svg);
        hit.addEventListener("mousemove", () => showTip(f, `<b>${c}</b><br>${s.name}: <b>${(o.yfmt || String)(v)}</b>`, x, y1));
        hit.addEventListener("mouseleave", () => hideTip(f));
      });
    });
    // category labels wider than their slot (narrow screens): every other one on a second line, or, if even that
    // does not fit, all of them at -45 degrees with the chart made taller to hold them
    const widest = Math.max(0, ...ticks.map(t => t.getComputedTextLength()));
    if (widest > 2 * gw - 4) {
      const y = m.t + ih + 12, extra = Math.ceil(widest * 0.71) + 16 - m.b;
      ticks.forEach(t => {
        t.setAttribute("y", y);
        t.setAttribute("text-anchor", "end");
        t.setAttribute("transform", `rotate(-45 ${t.getAttribute("x")} ${y})`);
      });
      if (extra > 0) { svg.setAttribute("viewBox", `0 0 ${f.W} ${f.H + extra}`); svg.setAttribute("height", f.H + extra); }
    } else if (widest > gw - 4) {
      ticks.forEach((t, i) => { if (i % 2) t.setAttribute("y", m.t + ih + 28); });
    }
    if (k > 1) legend(host, o.series.map((s, j) => ({ name: s.name, color: s.color || color(j + 1) })));
  }

  /** Correlation heat map with a blue-grey-red diverging scale. */
  function heatmap(host, o) {
    const n = o.labels.length, cell = Math.max(26, Math.min(44, (host.clientWidth - 130) / n));
    const W = 130 + n * cell + 10, H = 26 + n * cell + 10;
    const f = frame(host, { width: W, height: H, margin: { l: 130, t: 26, r: 10, b: 10 } });
    const { svg } = f;
    const div = (v) => {
      const a = Math.min(1, Math.abs(v));
      return v >= 0 ? `color-mix(in srgb, var(--bec-div-pos) ${Math.round(a * 100)}%, var(--bec-div-mid))`
                    : `color-mix(in srgb, var(--bec-div-neg) ${Math.round(a * 100)}%, var(--bec-div-mid))`;
    };
    o.matrix.forEach((row, i) => {
      const t = el("text", { x: 124, y: 26 + (i + 0.5) * cell + 4, "text-anchor": "end", class: "bec-barlabel" }, svg);
      t.textContent = o.labels[i];
      row.forEach((v, j) => {
        const r = el("rect", { x: 130 + j * cell + 1, y: 26 + i * cell + 1, width: cell - 2, height: cell - 2, rx: 2, fill: div(v) }, svg);
        if (cell >= 30) { const tx = el("text", { x: 130 + (j + 0.5) * cell, y: 26 + (i + 0.5) * cell + 4, "text-anchor": "middle", class: "bec-celltext" }, svg); tx.textContent = v.toFixed(2); }
        r.addEventListener("mousemove", () => showTip(f, `${o.labels[i]} x ${o.labels[j]}<br><b>${v.toFixed(3)}</b>`, 130 + j * cell, 26 + i * cell));
        r.addEventListener("mouseleave", () => hideTip(f));
      });
      const tc = el("text", { x: 130 + (i + 0.5) * cell, y: 18, "text-anchor": "middle", class: "bec-tick" }, svg);
      tc.textContent = String(i + 1);
    });
  }

  /** Canvas for the MCMC lab: log-density background, then points / paths drawn by the caller. */
  function densityCanvas(canvas, T, cols = 160) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    const [x0, x1, y0, y1] = T.range;
    const img = ctx.createImageData(W, H);
    const step = Math.max(1, Math.floor(W / cols));
    let maxlp = -Infinity;
    const grid = [];
    for (let py = 0; py < H; py += step) for (let px = 0; px < W; px += step) {
      const x = x0 + px / W * (x1 - x0), y = y1 - py / H * (y1 - y0);
      const lp = T.logp(x, y);
      grid.push([px, py, lp]);
      if (lp > maxlp) maxlp = lp;
    }
    const dark = document.documentElement.getAttribute("data-theme") === "dark" ||
      (!document.documentElement.getAttribute("data-theme") && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
    const bg = dark ? [26, 26, 25] : [252, 252, 251], hi = dark ? [57, 135, 229] : [42, 120, 214];
    grid.forEach(([px, py, lp]) => {
      const w = Math.exp(Math.max(lp - maxlp, -30));
      const a = Math.pow(w, 0.5) * 0.55;
      const c = bg.map((b, i) => Math.round(b + (hi[i] - b) * a));
      for (let dy = 0; dy < step; dy++) for (let dx = 0; dx < step; dx++) {
        const idx = ((py + dy) * W + (px + dx)) * 4;
        if (idx < img.data.length) { img.data[idx] = c[0]; img.data[idx + 1] = c[1]; img.data[idx + 2] = c[2]; img.data[idx + 3] = 255; }
      }
    });
    ctx.putImageData(img, 0, 0);
    return { ctx, toPx: (x, y) => [(x - x0) / (x1 - x0) * W, (y1 - y) / (y1 - y0) * H] };
  }

  root.BECCharts = { histogram, line, hbars, reliability, vbars, heatmap, densityCanvas, niceTicks, color };
})(typeof window !== "undefined" ? window : globalThis);

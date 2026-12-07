// Bayesian Earnings Casino - research terminal UI. Needs engine.js, charts.js, data/templates.js, data/research.js.
// @ts-check
(function () {
  "use strict";
  const B = window.BEC, C = window.BECCharts;
  const R = window.BEC_RESEARCH || {};
  const T = (window.BEC_TEMPLATES && window.BEC_TEMPLATES.payload) ? window.BEC_TEMPLATES.payload.companies : {};

  // ------------------------------------------------------------------------------------------- formatting
  const isMoney = m => ["revenue", "opex", "ebit", "ebitda", "net_income", "fcf", "gross_profit"].includes(m);
  const isRatio = m => ["gross_margin", "operating_margin", "ebitda_margin"].includes(m);
  function money(v) {
    if (!Number.isFinite(v)) return "n/a";
    const a = Math.abs(v);
    return (v < 0 ? "-" : "") + (a >= 1000 ? "$" + (a / 1000).toFixed(a >= 10000 ? 1 : 2) + "B" : "$" + a.toFixed(a >= 100 ? 0 : 1) + "M");
  }
  const pct = (v, d = 1) => (Number.isFinite(v) ? (v * 100).toFixed(d) + "%" : "n/a");
  const num = (v, d = 3) => (Number.isFinite(v) ? Number(v).toFixed(d) : "n/a");
  const fmtMeasure = (m, v) => (isMoney(m) ? money(v) : isRatio(m) ? pct(v, 1) : m.startsWith("eps") ? "$" + num(v, 2) : num(v, 3));
  const LABEL = { revenue: "Revenue", gross_margin: "Gross margin", operating_margin: "Operating margin", ebit: "EBIT", ebitda: "EBITDA",
                  eps_gaap: "EPS (GAAP)", eps: "EPS (adjusted)", fcf: "Free cash flow", net_income: "Net income", opex: "Operating expenses" };
  const DRIVER_LABEL = { rev_growth: "Revenue growth (log YoY)", gross_margin: "Gross margin", opex_growth: "Opex growth (log YoY)",
                         da_ratio: "D&A / revenue", nonop_ratio: "Non-operating / revenue", tax_rate: "Tax rate",
                         share_growth: "Share count growth", capex_ratio: "Capex / revenue", other_cash_ratio: "Other cash / revenue" };
  const KIND_LABEL = { guidance: "company guidance", naive: "naive benchmark", consensus: "consensus (entered)", user: "entered" };
  const h = (s) => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // ------------------------------------------------------------------------------------------------ state
  const tickers = Object.keys(T);
  const state = {
    tab: "overview", ticker: tickers.includes("NFLX") ? "NFLX" : tickers[0], n: 10000, seed: 20261201,
    corrScale: 1, paramUnc: true, shift: {}, sdMult: {}, exps: {}, dials: {}, sim: null, out: null, val: null,
    sensTarget: "eps_gaap", calTarget: "eps_beat", calPeriod: "test",
    calModels: { B1: true, B2: false, B3: true, B4: true, B5: false },
  };

  function company() { return T[state.ticker]; }
  function defaultExps(c) {
    return (c.scenarios.expectations || []).map(e => ({ measure: e.measure, value: e.value, kind: e.kind, source: e.source, py: e.p_above }));
  }
  function defaultDials(c) {
    const d = c.valuation.dials;
    return { discount_rate: d.discount_rate, terminal_growth: d.terminal_growth, long_run_margin: d.long_run_margin,
             long_run_margin_sd: d.long_run_margin_sd, roic: d.roic, roic_sd: d.roic_sd, tax_rate: d.tax_rate,
             net_debt: d.net_debt, shares: d.shares };
  }
  function resetCompany() {
    const c = company();
    state.shift = {}; state.sdMult = {}; state.corrScale = 1; state.paramUnc = true;
    state.exps[state.ticker] = state.exps[state.ticker] || defaultExps(c);
    state.dials[state.ticker] = state.dials[state.ticker] || defaultDials(c);
  }
  function simulate() {
    const c = company();
    const t0 = performance.now();
    state.sim = B.simulateCompany(c, { n: state.n, seed: state.seed, shift: state.shift, sdMult: state.sdMult,
                                       corrScale: state.corrScale, paramUncertainty: state.paramUnc });
    state.out = B.incomeStatement(state.sim, c.eps_adjustment || 0);
    state.val = B.valuation(state.sim, state.out, c, state.dials[state.ticker], 7);
    state.ms = performance.now() - t0;
  }

  // ------------------------------------------------------------------------------------------------ shell
  const TABS = [["overview", "Overview"], ["probabilities", "Earnings odds"], ["distributions", "Distributions"],
                ["simulator", "Scenario simulator"], ["posterior", "Prior to posterior"], ["mcmc", "MCMC lab"],
                ["sensitivity", "Sensitivity"], ["history", "Surprises & reactions"], ["calibration", "Calibration"],
                ["experiments", "Experiments"], ["maths", "Maths"]];
  let root;

  function shell() {
    root.innerHTML = `
      <div class="bec-shell">
        <div class="bec-top">
          <div class="bec-brand"><b>Bayesian Earnings Casino</b><span>distributions of company results, not point estimates</span></div>
          <div class="bec-ctl"><label for="bec-co">Company</label>
            <select id="bec-co">${tickers.map(t => `<option value="${t}" ${t === state.ticker ? "selected" : ""}>${t} - ${h(T[t].name)}</option>`).join("")}</select></div>
        </div>
        <nav class="bec-tabs" role="tablist">${TABS.map(([k, v]) => `<button role="tab" data-tab="${k}" aria-selected="${k === state.tab}">${v}</button>`).join("")}</nav>
        <div id="bec-panel" class="bec-panel"></div>
      </div>`;
    root.querySelector("#bec-co").addEventListener("change", e => { state.ticker = e.target.value; resetCompany(); simulate(); render(); });
    root.querySelectorAll(".bec-tabs button").forEach(b => b.addEventListener("click", () => {
      state.tab = b.dataset.tab;
      root.querySelectorAll(".bec-tabs button").forEach(x => x.setAttribute("aria-selected", String(x.dataset.tab === state.tab)));
      render();
    }));
  }
  function panel() { return root.querySelector("#bec-panel"); }
  function render() {
    stopLab();
    const fn = { overview, probabilities, distributions, simulator, posterior, mcmc, sensitivity, history, calibration, experiments, maths }[state.tab];
    panel().innerHTML = "";
    fn(panel());
  }
  function card(title, note, body, cls = "") {
    return `<section class="bec-card ${cls}"><div class="bec-card__head"><h3>${title}</h3>${note ? `<span class="bec-note">${note}</span>` : ""}</div>${body}</section>`;
  }
  const verdict = v => (v === true ? `<span class="bec-chip bec-chip--yes">supported</span>` : v === false ? `<span class="bec-chip bec-chip--no">not supported</span>` : `<span class="bec-chip">n/a</span>`);

  // --------------------------------------------------------------------------------------------- overview
  function overview(p) {
    const eb = (R.beat || {}).eps_beat, test = eb && eb.periods.test;
    const sr = (R.surprise || {}).rev, rx = R.reaction, dc = R.decision;
    const hy = (R.hypotheses || []);
    const stat = (v, l, sub) => `<div class="bec-stat"><b>${v}</b><span>${l}</span>${sub ? `<em>${sub}</em>` : ""}</div>`;
    p.innerHTML = `
      <div class="bec-grid bec-grid--even">
        ${card("What this is", "", `<p>A probabilistic earnings research platform: each company's next quarter is built from Bayesian
          driver models (revenue growth, margins, costs, taxes, share count, cash items) with correlated uncertainty, simulated thousands of
          times and compared with expectations. The research half asks, on 44,005 S&amp;P 500 announcements from 2004 to 2025 with
          I/B/E/S consensus and CRSP returns, whether Bayesian models predict <i>outcomes</i> (beat or miss, size of surprise) better than
          simple baselines, how prices <i>react</i> to surprises, and whether any of it improves trading decisions. Every hypothesis was
          pre-registered (commit <code>${h(R.preregistration_commit || "")}</code>) before the validation and test years were touched${R.preregistration_addendum_commit ?
          `; the guidance-revision hypotheses HG1-HG2 in an addendum (<code>${h(R.preregistration_addendum_commit)}</code>) before any revision model was fitted` : ""}${R.preregistration_addendum2_commit ?
          `; HJ1-HJ2, whether the predictable part of a revision is already priced, in a second addendum (<code>${h(R.preregistration_addendum2_commit)}</code>) before any return was examined` : ""}${R.preregistration_addendum3_commit ?
          `;${R.preregistration_addendum4_commit ? "" : " and"} HJ3-HJ4, the same test on 2005-2014, in a third (<code>${h(R.preregistration_addendum3_commit)}</code>) before any forecast for those years existed` : ""}${R.preregistration_addendum4_commit ?
          `; and HT1-HT3, whether the tone of the press release adds anything once the numbers and guidance are known, in a fourth (<code>${h(R.preregistration_addendum4_commit)}</code>) before any S&amp;P 500 release outside the exploratory semiconductor study was downloaded` : ""}.</p>
          <p class="bec-note">Outcome forecasts and price reactions are modelled separately on purpose: knowing the result is not the same as
          knowing how the market will take it.</p>`)}
        ${card("Headline results", "test period 2019-2025, out of sample", `<div class="bec-stats">
          ${test ? stat(num(test.B4.log_loss, 3), "EPS-beat log loss, features + HMC", `pooled base rate ${num(test.B1.log_loss, 3)}; AUC ${num(test.B4.auc, 2)}`) : ""}
          ${sr ? stat(pct(-sr.hypotheses.H4.estimate / sr.periods.test.S1.crps, 1), "lower revenue-surprise CRPS", "hierarchical Student-t vs pooled") : ""}
          ${sr ? stat(pct(sr.hypotheses.H5.mape_model, 2) + " vs " + pct(sr.hypotheses.H5.mape_consensus, 2), "revenue MAPE: bias-corrected vs consensus", "") : ""}
          ${rx ? stat(pct(rx.oos_r2_R2, 1), "of announcement-return variance explained", "by realised surprises and guidance") : ""}
          ${dc ? stat(num(dc.expected_vs_realised.corr_exp_ret_car, 3), "correlation of expected with realised returns", "the predictable part of beats is priced") : ""}
        </div>`)}
      </div>
      ${card("Pre-registered hypotheses", `${hy.filter(x => x.supported).length} of ${hy.length} supported`, `
        <table class="bec-table"><thead><tr><th>ID</th><th>Claim</th><th>Estimate</th><th>95% interval</th><th>Verdict</th></tr></thead><tbody>
        ${hy.map(x => `<tr><td>${x.id}</td><td>${h(x.claim)}</td><td class="num">${num(x.estimate, 4)}</td><td class="num">${Number.isFinite(x.lo) ? num(x.lo, 4) + " to " + num(x.hi, 4) : ""}</td><td>${verdict(x.supported)}</td></tr>`).join("")}
        </tbody></table><p class="bec-note">Details, failed checks and exploratory results are under Experiments and Calibration.</p>`)}
      <div class="bec-grid bec-grid--even">
        ${card("How a quarter is simulated", "", `<ol class="bec-steps">
          <li><b>History</b> - quarterly statements from SEC XBRL filings (public data).</li>
          <li><b>Drivers</b> - one conjugate Bayesian regression per driver, prior from about 1,000 companies (Compustat), posterior from this company.</li>
          <li><b>Dependence</b> - a Gaussian copula over driver innovations, correlations shrunk toward zero.</li>
          <li><b>Scenarios</b> - draw parameters and shocks, apply the accounting identities: revenue, margins, EBITDA, EPS, free cash flow.</li>
          <li><b>Odds</b> - probability of beating each expectation; surprise distribution; sensitivity; value per share by scenario.</li></ol>`)}
        ${card("Data and licences", "", `<ul class="bec-list">
          <li><b>Public</b>: SEC XBRL company facts (templates, history CSVs) - shipped in full.</li>
          <li><b>Licensed</b> (WRDS: I/B/E/S, CRSP, Compustat): used locally; only derived statistics (scores, calibration tables, coefficients) are published. No consensus figure appears here.</li>
          ${R.tone_sp500 ? `<li><b>Public, not shipped</b>: the earnings press releases (8-K item 2.02, SEC EDGAR) behind section K; only tone statistics are published.</li>` : ""}
          <li>Expectations in the company views are company guidance where public, otherwise a labelled naive benchmark - type your own consensus to replace it.</li></ul>`)}
      </div>`;
  }

  // ------------------------------------------------------------------------------------------ probabilities
  function expRows(c) { return state.exps[state.ticker] || []; }
  function probabilities(p) {
    const c = company();
    const exps = expRows(c);
    const rows = exps.map((e, i) => {
      const x = state.out[e.measure];
      if (!x) return "";
      const pa = B.probAbove(x, e.value);
      const se = Math.sqrt(pa * (1 - pa) / state.n);
      const sur = Array.from(x, v => (isRatio(e.measure) ? v - e.value : v / e.value - 1));
      const sq = B.summarize(sur);
      return `<tr><td>${LABEL[e.measure] || e.measure}</td>
        <td><input type="number" step="any" data-exp="${i}" value="${+Number(e.value).toPrecision(5)}" aria-label="expectation for ${e.measure}"></td>
        <td><span class="bec-chip ${e.kind === "naive" ? "" : "bec-chip--info"}">${KIND_LABEL[e.kind] || e.kind}</span></td>
        <td class="num"><b>${pct(pa)}</b> <span class="bec-note">&plusmn;${(1.96 * se * 100).toFixed(1)}pp</span></td>
        <td class="num">${pct(1 - pa)}</td>
        <td class="num">${Number.isFinite(e.py) ? pct(e.py) : ""}</td>
        <td class="num">${isRatio(e.measure) ? (sq.q05 * 100).toFixed(1) + " / " + (sq.q50 * 100).toFixed(1) + " / " + (sq.q95 * 100).toFixed(1) + " pp" : pct(sq.q05) + " / " + pct(sq.q50) + " / " + pct(sq.q95)}</td></tr>`;
    }).join("");
    const addable = ["revenue", "gross_margin", "operating_margin", "ebitda", "eps_gaap", "fcf"].filter(m => !exps.some(e => e.measure === m));
    p.innerHTML = `
      ${card(`${h(c.name)}: ${h(c.forecast_quarter)} versus expectations`, `${state.n.toLocaleString()} scenarios simulated in your browser (${state.ms.toFixed(0)} ms)`, `
        <table class="bec-table"><thead><tr><th>Measure</th><th>Expectation</th><th>Source</th><th>P(above)</th><th>P(below)</th><th>Python run</th><th>Surprise 5% / 50% / 95%</th></tr></thead>
        <tbody>${rows}</tbody></table>
        <div class="bec-row"><label>Add an expectation <select id="bec-add">${addable.map(m => `<option value="${m}">${LABEL[m]}</option>`).join("")}</select></label>
          <button id="bec-addbtn" class="bec-btn">Add (enter your consensus)</button><button id="bec-resetexp" class="bec-btn bec-btn--ghost">Reset</button></div>
        <p class="bec-note">P(above) is the share of simulated quarters above the number you enter. &plusmn; is the Monte Carlo 95% error.
          "Python run" is the reference simulation (20,000 draws) shipped with the template. Fair decimal odds of a beat = 1 / P(above).
          ${exps.some(e => e.kind === "guidance") ? "Guidance: " + h(exps.find(e => e.kind === "guidance").source) + "." : ""}</p>`)}
      <div class="bec-grid bec-grid--even" id="bec-exp-charts"></div>
      ${card("What drives the beat?", "", `<p class="bec-note">See Sensitivity for the variance decomposition and Scenario simulator to shift the drivers.</p>
        <ul class="bec-list">${(c.notes || []).map(n => `<li>${h(n)}</li>`).join("")}</ul>`)}`;
    p.querySelectorAll("input[data-exp]").forEach(inp => inp.addEventListener("change", () => {
      const e = expRows(c)[+inp.dataset.exp];
      e.value = parseFloat(inp.value); if (e.kind === "naive" || e.kind === "guidance") e.kind = "user"; e.py = NaN;
      render();
    }));
    p.querySelector("#bec-addbtn").addEventListener("click", () => {
      const m = p.querySelector("#bec-add").value;
      if (!m) return;
      const s = B.summarize(state.out[m]);
      expRows(c).push({ measure: m, value: +s.q50.toPrecision(4), kind: "consensus", source: "entered by you", py: NaN });
      render();
    });
    p.querySelector("#bec-resetexp").addEventListener("click", () => { state.exps[state.ticker] = defaultExps(c); render(); });
    const host = p.querySelector("#bec-exp-charts");
    exps.forEach((e, i) => {
      if (!state.out[e.measure]) return;
      const div = document.createElement("section");
      div.className = "bec-card";
      div.innerHTML = `<div class="bec-card__head"><h3>${LABEL[e.measure]}</h3><span class="bec-note">shaded: above ${fmtMeasure(e.measure, e.value)}</span></div><div class="bec-plot"></div>`;
      host.appendChild(div);
      const hst = B.histogram(state.out[e.measure], 44);
      C.histogram(div.querySelector(".bec-plot"), { edges: hst.edges, counts: hst.counts, shadeAbove: e.value,
        markers: [{ x: e.value, label: KIND_LABEL[e.kind] || "expectation" }], xfmt: v => fmtMeasure(e.measure, v), height: 210, label: `${e.measure} distribution` });
    });
  }

  // ------------------------------------------------------------------------------------------ distributions
  function distributions(p) {
    const c = company();
    const ms = ["revenue", "gross_margin", "operating_margin", "ebitda", "eps_gaap", "fcf"];
    const qrow = m => { const s = B.summarize(state.out[m]); return `<tr><td>${LABEL[m]}</td>${["q05", "q25", "q50", "q75", "q95"].map(k => `<td class="num">${fmtMeasure(m, s[k])}</td>`).join("")}<td class="num">${fmtMeasure(m, s.mean)}</td></tr>`; };
    p.innerHTML = `
      ${card(`${h(c.name)} - ${h(c.forecast_quarter)} outcome distribution`, `from ${c.n_history_quarters} quarters of SEC history; last reported ${h(c.last_reported_quarter)}`, `
        <table class="bec-table"><thead><tr><th></th><th>5%</th><th>25%</th><th>median</th><th>75%</th><th>95%</th><th>mean</th></tr></thead><tbody>${ms.map(qrow).join("")}</tbody></table>`)}
      <div class="bec-grid bec-grid--even">${ms.map(m => `<section class="bec-card"><div class="bec-card__head"><h3>${LABEL[m]}</h3></div><div class="bec-plot" data-m="${m}"></div></section>`).join("")}</div>
      <div class="bec-grid bec-grid--even">
        <section class="bec-card"><div class="bec-card__head"><h3>Revenue history and the forecast</h3><span class="bec-note">band: 5-95% of scenarios</span></div><div class="bec-plot" id="bec-hist-rev"></div></section>
        <section class="bec-card"><div class="bec-card__head"><h3>Margins history and the forecast</h3><span class="bec-note">gross and operating margin</span></div><div class="bec-plot" id="bec-hist-mar"></div></section>
      </div>`;
    p.querySelectorAll(".bec-plot[data-m]").forEach(div => {
      const m = div.dataset.m, hst = B.histogram(state.out[m], 40), s = B.summarize(state.out[m]);
      C.histogram(div, { edges: hst.edges, counts: hst.counts, xfmt: v => fmtMeasure(m, v), height: 190,
        markers: [{ x: s.q50, label: "median" }, { x: s.q05, label: "5%", dash: true }, { x: s.q95, label: "95%", dash: true }] });
    });
    const hist = c.history.filter(r => r.revenue !== null).slice(-24);
    const xi = hist.map((_, i) => i);
    const sr = B.summarize(state.out.revenue), sg = B.summarize(state.out.gross_margin), so = B.summarize(state.out.operating_margin);
    const labels = hist.map(r => r.period_end.slice(0, 7)).concat([c.forecast_quarter]);
    const xf = v => labels[Math.round(v)] || "";
    C.line(p.querySelector("#bec-hist-rev"), { series: [{ name: "reported", x: xi, y: hist.map(r => r.revenue), color: C.color(1) },
      { name: "forecast median", x: [xi.length - 1, xi.length], y: [hist[hist.length - 1].revenue, sr.q50], color: C.color(2), dash: true }],
      band: { x: [xi.length - 1, xi.length], lo: [hist[hist.length - 1].revenue, sr.q05], hi: [hist[hist.length - 1].revenue, sr.q95], color: C.color(2) },
      xfmt: xf, yfmt: money, height: 230, nx: 6 });
    C.line(p.querySelector("#bec-hist-mar"), { series: [
      { name: "gross margin", x: xi.concat([xi.length]), y: hist.map(r => r.gross_margin).concat([sg.q50]), color: C.color(1), points: false },
      { name: "operating margin", x: xi.concat([xi.length]), y: hist.map(r => r.revenue ? r.operating_income / r.revenue : NaN).concat([so.q50]), color: C.color(2) }],
      xfmt: xf, yfmt: v => pct(v, 0), height: 230, nx: 6 });
  }

  // -------------------------------------------------------------------------------------------- simulator
  const SHIFT_RANGE = { rev_growth: 0.25, gross_margin: 0.06, opex_growth: 0.25, da_ratio: 0.02, nonop_ratio: 0.03,
                        tax_rate: 0.1, share_growth: 0.05, capex_ratio: 0.05, other_cash_ratio: 0.08 };
  function simulator(p) {
    const c = company(), dl = state.dials[state.ticker];
    const drows = c.driver_order.map(nm => {
      const r = SHIFT_RANGE[nm] || 0.05, v = state.shift[nm] || 0, k = state.sdMult[nm] || 1;
      return `<tr><td>${DRIVER_LABEL[nm] || nm}</td>
        <td><input type="range" min="${-r}" max="${r}" step="${r / 50}" value="${v}" data-shift="${nm}" aria-label="shift ${nm}"><span class="bec-val" data-shiftv="${nm}">${(v >= 0 ? "+" : "") + v.toFixed(3)}</span></td>
        <td><input type="range" min="0.25" max="3" step="0.05" value="${k}" data-sd="${nm}" aria-label="uncertainty ${nm}"><span class="bec-val" data-sdv="${nm}">x${k.toFixed(2)}</span></td></tr>`;
    }).join("");
    const dial = (k, lab, step, mult = 100, unit = "%") => `<label class="bec-dial">${lab}<input type="number" step="${step}" data-dial="${k}" value="${+(dl[k] * mult).toFixed(4)}"><span>${unit}</span></label>`;
    p.innerHTML = `
      <div class="bec-grid">
        ${card("Driver assumptions", "shift = change to the modelled quantity (e.g. +0.05 revenue growth = 5 log points); uncertainty = multiplier on its shock", `
          <table class="bec-table bec-table--controls"><thead><tr><th>Driver</th><th>Shift</th><th>Uncertainty</th></tr></thead><tbody>${drows}</tbody></table>
          <div class="bec-row">
            <label>Correlation strength <input type="range" min="0" max="1" step="0.05" value="${state.corrScale}" id="bec-corr"><span class="bec-val" id="bec-corrv">${state.corrScale.toFixed(2)}</span></label>
            <label><input type="checkbox" id="bec-punc" ${state.paramUnc ? "checked" : ""}> parameter uncertainty</label>
            <label>Scenarios <select id="bec-n">${[2000, 10000, 50000].map(n => `<option ${n === state.n ? "selected" : ""} value="${n}">${n.toLocaleString()}</option>`).join("")}</select></label>
            <button class="bec-btn bec-btn--ghost" id="bec-simreset">Reset</button></div>`)}
        ${card("Odds now", "", `<div id="bec-sim-odds"></div>`)}
      </div>
      <div class="bec-grid bec-grid--even">
        <section class="bec-card"><div class="bec-card__head"><h3>EPS (GAAP) across scenarios</h3></div><div class="bec-plot" id="bec-sim-eps"></div></section>
        <section class="bec-card"><div class="bec-card__head"><h3>Value per share across scenarios</h3><span class="bec-note">illustrative DCF; dials below</span></div><div class="bec-plot" id="bec-sim-val"></div></section>
      </div>
      ${card("Scenario-dependent valuation", "", `<div class="bec-row bec-row--dials">
          ${dial("discount_rate", "Discount rate", 0.25)}${dial("terminal_growth", "Terminal growth", 0.25)}${dial("long_run_margin", "Long-run EBIT margin", 0.5)}
          ${dial("roic", "Return on new capital", 1)}${dial("tax_rate", "Tax rate", 1)}${dial("net_debt", "Net debt", 1, 1, "$M")}</div>
        <div id="bec-sim-valtab"></div>
        <p class="bec-note">Next year's growth comes from the simulated quarter and fades to terminal growth over five years; the margin moves from the
          simulated quarter's to an uncertain long-run margin; FCF = NOPAT (1 - g / ROIC). ${h(c.valuation.dials.margin_note || "")} Not a price target.</p>`)}`;
    const rerun = () => { simulate(); drawSim(p); };
    p.querySelectorAll("input[data-shift]").forEach(inp => inp.addEventListener("input", () => {
      state.shift[inp.dataset.shift] = parseFloat(inp.value);
      p.querySelector(`[data-shiftv="${inp.dataset.shift}"]`).textContent = (inp.value >= 0 ? "+" : "") + parseFloat(inp.value).toFixed(3);
    }));
    p.querySelectorAll("input[data-shift], input[data-sd]").forEach(inp => inp.addEventListener("change", rerun));
    p.querySelectorAll("input[data-sd]").forEach(inp => inp.addEventListener("input", () => {
      state.sdMult[inp.dataset.sd] = parseFloat(inp.value);
      p.querySelector(`[data-sdv="${inp.dataset.sd}"]`).textContent = "x" + parseFloat(inp.value).toFixed(2);
    }));
    p.querySelector("#bec-corr").addEventListener("input", e => { state.corrScale = parseFloat(e.target.value); p.querySelector("#bec-corrv").textContent = state.corrScale.toFixed(2); });
    p.querySelector("#bec-corr").addEventListener("change", rerun);
    p.querySelector("#bec-punc").addEventListener("change", e => { state.paramUnc = e.target.checked; rerun(); });
    p.querySelector("#bec-n").addEventListener("change", e => { state.n = parseInt(e.target.value, 10); rerun(); });
    p.querySelector("#bec-simreset").addEventListener("click", () => { state.shift = {}; state.sdMult = {}; state.corrScale = 1; state.paramUnc = true; state.dials[state.ticker] = defaultDials(c); simulate(); render(); });
    p.querySelectorAll("input[data-dial]").forEach(inp => inp.addEventListener("change", () => {
      const k = inp.dataset.dial; dl[k] = parseFloat(inp.value) / (k === "net_debt" ? 1 : 100); rerun();
    }));
    drawSim(p);
  }
  function drawSim(p) {
    const c = company();
    const exps = expRows(c);
    p.querySelector("#bec-sim-odds").innerHTML = `<table class="bec-table"><thead><tr><th>Measure</th><th>Expectation</th><th>P(above)</th></tr></thead><tbody>
      ${exps.map(e => `<tr><td>${LABEL[e.measure]}</td><td class="num">${fmtMeasure(e.measure, e.value)}</td><td class="num"><b>${pct(B.probAbove(state.out[e.measure], e.value))}</b></td></tr>`).join("")}
      </tbody></table><p class="bec-note">${state.n.toLocaleString()} scenarios, ${state.ms.toFixed(0)} ms. Median revenue ${money(B.summarize(state.out.revenue).q50)}, median EPS $${num(B.summarize(state.out.eps_gaap).q50, 2)}.</p>`;
    const he = B.histogram(state.out.eps_gaap, 44);
    const epsExp = exps.find(e => e.measure === "eps_gaap");
    C.histogram(p.querySelector("#bec-sim-eps"), { edges: he.edges, counts: he.counts, xfmt: v => "$" + v.toFixed(2), height: 220,
      shadeAbove: epsExp ? epsExp.value : undefined, markers: epsExp ? [{ x: epsExp.value, label: KIND_LABEL[epsExp.kind] }] : [] });
    const hv = B.histogram(state.val.values, 44);
    const sv = B.summarize(state.val.values);
    C.histogram(p.querySelector("#bec-sim-val"), { edges: hv.edges, counts: hv.counts, xfmt: v => "$" + v.toFixed(0), height: 220,
      markers: [{ x: sv.q50, label: "median" }] });
    // scenario buckets by next-quarter EPS
    const eps = state.out.eps_gaap, r = B.ranks(eps), n = eps.length;
    const buckets = [["Bear: bottom 20% of next-quarter EPS", q => q <= 0.2], ["Base: middle 60%", q => q > 0.2 && q < 0.8], ["Bull: top 20%", q => q >= 0.8]];
    const rows = buckets.map(([lab, f]) => {
      let s = 0, k = 0, se = 0;
      for (let i = 0; i < n; i++) if (f(r[i] / n)) { s += state.val.values[i]; se += eps[i]; k++; }
      return `<tr><td>${lab}</td><td class="num">${pct(k / n, 0)}</td><td class="num">$${num(se / k, 2)}</td><td class="num"><b>$${(s / k).toFixed(1)}</b></td></tr>`;
    }).join("");
    p.querySelector("#bec-sim-valtab").innerHTML = `<table class="bec-table"><thead><tr><th>Scenario</th><th>Probability</th><th>Mean EPS next quarter</th><th>Mean value per share</th></tr></thead>
      <tbody>${rows}<tr><td>Probability-weighted</td><td class="num">100%</td><td class="num">$${num(B.mean(eps), 2)}</td><td class="num"><b>$${B.mean(state.val.values).toFixed(1)}</b></td></tr></tbody></table>
      <p class="bec-note">Terminal value is ${pct(state.val.terminalShare, 0)} of enterprise value on average: one quarter moves value through next year's growth and the margin path, little else.</p>`;
  }

  // ------------------------------------------------------------------------------------- prior to posterior
  const pp = { a: 9.9, b: 4.1, seq: [] };
  const gp = { alpha: null, seq: [] };          // guidance-habits widget: Dirichlet prior, clicked revisions (0/1/2)
  const GLAB = ["lower", "maintain", "raise"];
  function guidancePopulation() {
    const g = R.guidance, fits = g && g.g3_hyper;
    return fits && fits.length ? fits.filter(f => f.year <= 2025).slice(-1)[0] : null;
  }
  function posterior(p) {
    const c = company();
    const eb = (R.beat || {}).eps_beat;
    const hyp = eb && eb.b3_hyper && eb.b3_hyper.length ? eb.b3_hyper[eb.b3_hyper.length - 1] : null;
    const sr = B.summarize(state.out.revenue);
    const guide = expRows(c).find(e => e.measure === "revenue");
    p.innerHTML = `
      <div class="bec-grid bec-grid--even">
        ${card("Learning a beat rate (beta-binomial)", "click outcomes; the posterior updates exactly", `
          <div class="bec-row"><label>Prior a <input type="number" id="bec-pa" step="0.1" min="0.1" value="${pp.a}"></label>
            <label>Prior b <input type="number" id="bec-pb" step="0.1" min="0.1" value="${pp.b}"></label>
            ${hyp ? `<button class="bec-btn bec-btn--ghost" id="bec-pop">Population prior (S&amp;P 500, ${hyp.year})</button>` : ""}
            <button class="bec-btn bec-btn--ghost" id="bec-flat">Flat prior</button></div>
          <div class="bec-row"><button class="bec-btn" id="bec-beat">Beat</button><button class="bec-btn" id="bec-miss">Miss</button>
            <button class="bec-btn bec-btn--ghost" id="bec-clear">Clear</button><span class="bec-seq" id="bec-seq"></span></div>
          <div class="bec-plot" id="bec-pp-plot"></div><div id="bec-pp-read"></div>`)}
        ${card("Guidance as a noisy measurement (normal-normal)", "precisions add; the posterior mean is precision-weighted", `
          <div class="bec-row"><label>Model mean <input type="number" id="bec-nm" value="${sr.q50.toFixed(1)}"></label>
            <label>Model sd <input type="number" id="bec-ns" value="${((sr.q95 - sr.q05) / 3.29).toFixed(1)}"></label></div>
          <div class="bec-row"><label>Guidance / consensus <input type="number" id="bec-gz" value="${guide ? guide.value : sr.q50.toFixed(1)}"></label>
            <label>its error sd <input type="number" id="bec-gs" value="${(0.02 * sr.q50).toFixed(1)}"></label></div>
          <div class="bec-plot" id="bec-nn-plot"></div><div id="bec-nn-read"></div>`)}
      </div>
      <div class="bec-grid bec-grid--even">
        ${card(`Driver coefficients: prior vs posterior (${h(c.ticker)})`, h(c.prior_source), `<div class="bec-plot" id="bec-coef"></div>
          <p class="bec-note">Each bar: mean &plusmn; 2 sd. Grey = population prior (fitted across companies), colour = posterior after this company's history.
          Narrow posterior = the data spoke; posterior on top of the prior = the history was too short or too noisy to move it.</p>`)}
        ${card("Hierarchical shrinkage: eight schools", "exact grid posterior (BDA3 5.5)", `<div class="bec-plot" id="bec-shrink"></div>
          <p class="bec-note">Each school's raw estimate (open) is pulled toward the population mean (filled), more so the noisier it is. The same
          mechanism shrinks a company's beat record toward the S&amp;P 500 rate in model B3.</p>`)}
      </div>
      <div class="bec-grid bec-grid--even">
        ${card("Guidance habits (Dirichlet-multinomial)", "click a company's past full-year EPS guidance updates", `
          <div class="bec-row"><label>Prior lower <input type="number" id="bec-ga0" step="0.1" min="0.05"></label>
            <label>maintain <input type="number" id="bec-ga1" step="0.1" min="0.05"></label>
            <label>raise <input type="number" id="bec-ga2" step="0.1" min="0.05"></label></div>
          <div class="bec-row">${guidancePopulation() ? `<button class="bec-btn bec-btn--ghost" id="bec-gpop">Population prior (S&amp;P 500, ${guidancePopulation().year})</button>` : ""}
            <button class="bec-btn bec-btn--ghost" id="bec-gflat">Flat prior (1, 1, 1)</button></div>
          <div class="bec-row"><button class="bec-btn" data-g="0">Lower</button><button class="bec-btn" data-g="1">Maintain</button><button class="bec-btn" data-g="2">Raise</button>
            <button class="bec-btn bec-btn--ghost" id="bec-gclear">Clear</button><span class="bec-seq" id="bec-gseq"></span></div>
          <div class="bec-plot" id="bec-g-plot"></div><div id="bec-g-read"></div>`)}
        ${card("Ordered logit: one score, three outcomes", "model G4: P(y &le; k) = &sigma;(c<sub>k</sub> - x'&beta;)", `<div class="bec-plot" id="bec-ol-plot"></div>
          <div class="bec-plot" id="bec-ol-coef"></div><div id="bec-ol-read"></div>`)}
      </div>`;
    const drawPP = () => {
      const k = pp.seq.filter(Boolean).length, n = pp.seq.length;
      const post = B.betaBinomialUpdate(pp.a, pp.b, k, n);
      const xs = Array.from({ length: 199 }, (_, i) => (i + 1) / 200);
      const lik = xs.map(x => Math.exp(k * Math.log(x) + (n - k) * Math.log(1 - x)));
      const lmax = Math.max(...lik), pmax = Math.max(...xs.map(x => B.betaPdf(x, post.a, post.b)));
      const ser = [{ name: "prior", x: xs, y: xs.map(x => B.betaPdf(x, pp.a, pp.b)), color: "var(--bec-muted-ink)", dash: true }];
      if (n > 0) ser.push({ name: "likelihood (scaled)", x: xs, y: lik.map(v => v / lmax * pmax), color: C.color(2) });
      ser.push({ name: "posterior", x: xs, y: xs.map(x => B.betaPdf(x, post.a, post.b)), color: C.color(1) });
      C.line(p.querySelector("#bec-pp-plot"), { series: ser,
        xfmt: v => pct(v, 0), yfmt: v => v.toFixed(1), height: 220, xlabel: "beat probability" });
      p.querySelector("#bec-seq").textContent = pp.seq.map(b => (b ? "B" : "m")).join(" ") || "no quarters yet";
      const m = post.a / (post.a + post.b);
      p.querySelector("#bec-pp-read").innerHTML = `<p class="bec-note">${k} beats in ${n} quarters. Posterior Beta(${post.a.toFixed(1)}, ${post.b.toFixed(1)}):
        P(next beat) = <b>${pct(m)}</b>; the prior is worth ${(pp.a + pp.b).toFixed(1)} quarters, so the data weight is ${pct(n / (n + pp.a + pp.b), 0)}.</p>`;
    };
    p.querySelector("#bec-beat").addEventListener("click", () => { pp.seq.push(true); drawPP(); });
    p.querySelector("#bec-miss").addEventListener("click", () => { pp.seq.push(false); drawPP(); });
    p.querySelector("#bec-clear").addEventListener("click", () => { pp.seq = []; drawPP(); });
    p.querySelector("#bec-pa").addEventListener("change", e => { pp.a = Math.max(0.1, +e.target.value); drawPP(); });
    p.querySelector("#bec-pb").addEventListener("change", e => { pp.b = Math.max(0.1, +e.target.value); drawPP(); });
    p.querySelector("#bec-flat").addEventListener("click", () => { pp.a = 1; pp.b = 1; posterior(panel()); });
    if (hyp) p.querySelector("#bec-pop").addEventListener("click", () => { pp.a = +hyp.alpha.toFixed(2); pp.b = +hyp.beta.toFixed(2); posterior(panel()); });
    drawPP();
    const drawNN = () => {
      const m0 = +p.querySelector("#bec-nm").value, s0 = Math.max(1e-6, +p.querySelector("#bec-ns").value);
      const z = +p.querySelector("#bec-gz").value, sz = Math.max(1e-6, +p.querySelector("#bec-gs").value);
      const post = B.normalUpdate(m0, s0, z, sz);
      const lo = Math.min(m0 - 3.5 * s0, z - 3.5 * sz), hi = Math.max(m0 + 3.5 * s0, z + 3.5 * sz);
      const xs = Array.from({ length: 200 }, (_, i) => lo + (hi - lo) * i / 199);
      C.line(p.querySelector("#bec-nn-plot"), { series: [
        { name: "model prior", x: xs, y: xs.map(x => B.normPdf(x, m0, s0)), color: "var(--bec-muted-ink)", dash: true },
        { name: "guidance likelihood", x: xs, y: xs.map(x => B.normPdf(x, z, sz)), color: C.color(2) },
        { name: "posterior", x: xs, y: xs.map(x => B.normPdf(x, post.mean, post.sd)), color: C.color(1) }],
        xfmt: v => money(v), yfmt: () => "", height: 220 });
      const w = (1 / sz ** 2) / (1 / s0 ** 2 + 1 / sz ** 2);
      p.querySelector("#bec-nn-read").innerHTML = `<p class="bec-note">Posterior ${money(post.mean)} &plusmn; ${money(post.sd)}. Weight on the guidance = its precision share = <b>${pct(w, 0)}</b>.
        Guidance is usually far more precise than a history-only model, so it dominates; the company's typical beat of its own guide (a bias term) is what
        model C adds on top.</p>`;
    };
    ["#bec-nm", "#bec-ns", "#bec-gz", "#bec-gs"].forEach(id => p.querySelector(id).addEventListener("change", drawNN));
    drawNN();
    // guidance habits: Dirichlet(alpha) prior + clicked revisions -> posterior predictive of the next revision
    const pop = guidancePopulation();
    if (!gp.alpha) gp.alpha = pop ? pop.alpha.map(a => +a.toFixed(2)) : [1, 1, 1];
    const drawG = () => {
      [0, 1, 2].forEach(k => { p.querySelector(`#bec-ga${k}`).value = gp.alpha[k]; });
      const cnt = [0, 1, 2].map(k => gp.seq.filter(v => v === k).length), n = gp.seq.length;
      const A = gp.alpha.reduce((x, y) => x + y, 0);
      const prior = gp.alpha.map(a => a / A), own = B.dirichletPredictive([1, 1, 1], cnt), post = B.dirichletPredictive(gp.alpha, cnt);
      C.vbars(p.querySelector("#bec-g-plot"), { cats: GLAB, series: [
        { name: "prior mix", values: prior, color: "var(--bec-muted-ink)" },
        { name: "company only, Dir(1,1,1)", values: own, color: C.color(3) },
        { name: "posterior predictive", values: post, color: C.color(1) }], yfmt: v => pct(v, 0), height: 220 });
      p.querySelector("#bec-gseq").textContent = gp.seq.map(v => "LMR"[v]).join(" ") || "no updates yet";
      p.querySelector("#bec-g-read").innerHTML = `<p class="bec-note">${n} earlier updates (${cnt[2]} raised, ${cnt[1]} maintained, ${cnt[0]} lowered).
        P(next update is a raise) = <b>${pct(post[2])}</b>, a cut = <b>${pct(post[0])}</b>. The prior is worth ${A.toFixed(1)} updates, so the company's
        own record carries ${pct(n / (n + A), 0)} of the weight. Model G3 does exactly this with discounted counts and a prior fitted to all S&amp;P 500 companies
        (log evidence of this sequence: ${num(B.dirichletLogMarginal(cnt, gp.alpha), 2)}).</p>`;
    };
    p.querySelectorAll("button[data-g]").forEach(b => b.addEventListener("click", () => { gp.seq.push(+b.dataset.g); drawG(); }));
    p.querySelector("#bec-gclear").addEventListener("click", () => { gp.seq = []; drawG(); });
    [0, 1, 2].forEach(k => p.querySelector(`#bec-ga${k}`).addEventListener("change", e => { gp.alpha[k] = Math.max(0.05, +e.target.value); drawG(); }));
    p.querySelector("#bec-gflat").addEventListener("click", () => { gp.alpha = [1, 1, 1]; drawG(); });
    if (pop) p.querySelector("#bec-gpop").addEventListener("click", () => { gp.alpha = pop.alpha.map(a => +a.toFixed(2)); drawG(); });
    drawG();
    // ordered logit: class probabilities along the linear score, with the latest fitted cutpoints and slopes
    const g4 = R.guidance && R.guidance.g4_fits ? R.guidance.g4_fits : {};
    const g4y = Object.keys(g4).filter(y => +y <= 2025).sort().slice(-1)[0];
    const fit = g4y ? g4[g4y] : { cut1_mean: -1.5, cut2_mean: 0.5 };
    const etas = Array.from({ length: 161 }, (_, i) => -4 + i * 0.05);
    const sig = x => 1 / (1 + Math.exp(-x));
    C.line(p.querySelector("#bec-ol-plot"), { series: [
      { name: "P(lower)", x: etas, y: etas.map(e => sig(fit.cut1_mean - e)), color: C.color(8) },
      { name: "P(maintain)", x: etas, y: etas.map(e => sig(fit.cut2_mean - e) - sig(fit.cut1_mean - e)), color: "var(--bec-muted-ink)" },
      { name: "P(raise)", x: etas, y: etas.map(e => 1 - sig(fit.cut2_mean - e)), color: C.color(1) }],
      xfmt: v => v.toFixed(1), yfmt: v => pct(v, 0), height: 200, xlabel: "linear score x'β (standardised features)" });
    const FL = { g3_direction: "own habit: P(raise) - P(lower) from G3", beat_rate: "own EPS-beat rate (3y half-life)", rev3m: "3-month consensus revision",
                 updown: "analyst up/down balance", disp: "forecast dispersion", log_mcap: "log market cap" };
    if (g4y) {
      C.hbars(p.querySelector("#bec-ol-coef"), { rows: fit.features.map((f, j) => ({ label: FL[f] || f, value: fit.beta_mean[j],
        color: fit.beta_mean[j] >= 0 ? "var(--s1)" : "var(--s8)", note: `${fit.beta_mean[j].toFixed(3)} ± ${fit.beta_sd[j].toFixed(3)}` })), fmt: v => v.toFixed(2), labelWidth: 230 });
      p.querySelector("#bec-ol-read").innerHTML = `<p class="bec-note">Fit at the start of ${g4y} on ${fit.n_train.toLocaleString()} earlier S&amp;P 500 updates (two chains,
        max R-hat ${num(fit.rhat_max, 3)}, ${fit.divergent} divergences). One score moves probability from "lower" through "maintain" to "raise"; the cutpoints
        c<sub>1</sub> = ${num(fit.cut1_mean, 2)} and c<sub>2</sub> = ${num(fit.cut2_mean, 2)} set where. Coefficients are per standard deviation of each feature.</p>`;
    }
    // coefficients
    const rows = [];
    c.driver_order.forEach(nm => {
      const d = c.drivers[nm];
      d.names.forEach((reg, j) => {
        if (reg === "const") return;
        rows.push({ label: `${(DRIVER_LABEL[nm] || nm).split(" (")[0]}: ${reg.replace("parent:rev_growth", "revenue growth").replace("lag", "lag ")}`,
                    pm: d.prior_mean[j], ps: d.prior_sd[j], m: d.mean[j], s: d.sd[j] });
      });
    });
    const host = p.querySelector("#bec-coef");
    const W = Math.max(host.clientWidth, 320), H = rows.length * 24 + 40, lw = 200;
    const lo = Math.min(...rows.map(r => Math.min(r.pm - 2 * r.ps, r.m - 2 * r.s)), -0.5), hi = Math.max(...rows.map(r => Math.max(r.pm + 2 * r.ps, r.m + 2 * r.s)), 1.5);
    const X = v => lw + (Math.min(Math.max(v, lo), hi) - lo) / (hi - lo) * (W - lw - 16);
    host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" class="bec-chart">
      ${C.niceTicks(lo, hi, 5).map(t => `<line x1="${X(t)}" x2="${X(t)}" y1="6" y2="${H - 22}" class="bec-grid"/><text x="${X(t)}" y="${H - 8}" text-anchor="middle" class="bec-tick">${t}</text>`).join("")}
      ${rows.map((r, i) => { const y = 14 + i * 24; return `<text x="${lw - 8}" y="${y + 4}" text-anchor="end" class="bec-barlabel">${h(r.label)}</text>
        <line x1="${X(r.pm - 2 * r.ps)}" x2="${X(r.pm + 2 * r.ps)}" y1="${y - 4}" y2="${y - 4}" stroke="var(--bec-muted-ink)" stroke-width="3" stroke-linecap="round" opacity="0.55"/>
        <line x1="${X(r.m - 2 * r.s)}" x2="${X(r.m + 2 * r.s)}" y1="${y + 4}" y2="${y + 4}" stroke="var(--s1)" stroke-width="3" stroke-linecap="round"/>
        <circle cx="${X(r.m)}" cy="${y + 4}" r="4" fill="var(--s1)" stroke="var(--bec-surface)" stroke-width="2"><title>posterior ${r.m.toFixed(3)} &#177; ${r.s.toFixed(3)}; prior ${r.pm.toFixed(3)} &#177; ${r.ps.toFixed(3)}</title></circle>`; }).join("")}
      </svg>`;
    // eight schools
    const es = (R.samplers || {}).eight_schools;
    if (es && es.exact_grid) {
      const y8 = [28, 8, -3, 7, -1, 1, 18, 12], th = es.exact_grid.theta_mean;
      const sh = p.querySelector("#bec-shrink");
      C.line(sh, { series: [{ name: "raw estimate y_j", x: y8.map((_, i) => i + 1), y: y8, color: C.color(2), points: true },
        { name: "posterior mean", x: th.map((_, i) => i + 1), y: th, color: C.color(1), points: true }],
        xfmt: v => "school " + v, yfmt: v => v.toFixed(0), height: 230, xmin: 0.5, xmax: 8.5, legend: true });
    }
  }

  // -------------------------------------------------------------------------------------------- MCMC lab
  let lab = null;
  function stopLab() { if (lab && lab.timer) { clearInterval(lab.timer); lab.timer = null; } }
  function mcmc(p) {
    const sc = (R.samplers || {}).eight_schools || {};
    const bl = (R.samplers || {}).beat_logistic || {};
    const rowsS = Object.entries(sc).filter(([k]) => k !== "exact_grid").map(([k, v]) => `<tr><td>${k.replace(/_/g, " ")}</td><td class="num">${num(v.mu_mean, 2)}</td><td class="num">${num(v.tau_mean, 2)}</td><td class="num">${num(v.rhat_tau, 3)}</td><td class="num">${num(v.ess_bulk_tau, 0)}</td><td class="num">${num(v.ess_per_second_tau, 0)}</td><td class="num">${v.divergences ?? ""}</td></tr>`).join("");
    p.innerHTML = `
      <div class="bec-grid">
        ${card("Sampler playground", "the same algorithms as bec.inference, on 2-D targets", `
          <div class="bec-row">
            <label>Target <select id="lab-t">${Object.entries(B.TARGETS).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join("")}</select></label>
            <label>Sampler <select id="lab-s"><option value="mh">Random-walk Metropolis</option><option value="gibbs">Gibbs</option><option value="hmc">Hamiltonian Monte Carlo</option></select></label>
            <label>Step <input type="number" id="lab-step" value="0.5" step="0.05" min="0.01"></label>
            <label>Leapfrog steps <input type="number" id="lab-L" value="20" step="1" min="1" max="200"></label>
            <button class="bec-btn" id="lab-run">Run</button><button class="bec-btn bec-btn--ghost" id="lab-stepbtn">Step</button><button class="bec-btn bec-btn--ghost" id="lab-reset">Reset</button></div>
          <div class="bec-lab"><canvas id="lab-c" width="560" height="420" aria-label="sampler canvas"></canvas>
            <div class="bec-lab__side"><div id="lab-stats"></div><div class="bec-plot" id="lab-trace"></div></div></div>
          <p class="bec-note" id="lab-help"></p>`)}
      </div>
      <div class="bec-grid bec-grid--even">
        ${card("Eight schools: exact answer vs samplers", "half-Cauchy(5) prior on tau; Gibbs uses the uniform prior (exact value shown)", `
          <p class="bec-note">Exact grid posterior: mu ${num((sc.exact_grid || {}).mu_mean, 2)}, mean tau ${num((sc.exact_grid || {}).tau_mean, 2)}.</p>
          <table class="bec-table"><thead><tr><th>Sampler</th><th>mean mu</th><th>mean tau</th><th>R-hat (tau)</th><th>ESS bulk</th><th>ESS / s</th><th>divergences</th></tr></thead><tbody>${rowsS}</tbody></table>`)}
        ${card("Beat model (EPS, 2004-2014 training data)", "own HMC vs NumPyro NUTS vs Laplace", `<div class="bec-plot" id="lab-beta"></div>
          <p class="bec-note">${bl.hmc ? `Own HMC: ${num(bl.hmc.seconds, 1)} s, min ESS ${num(bl.hmc.min_ess_beta, 0)} for the slopes, max R-hat ${num(bl.hmc.max_rhat, 3)} (4 chains x 1,000 draws, ${bl.hmc.n.toLocaleString()} events).` : ""}
          ${bl.numpyro_nuts ? ` NumPyro NUTS: ${num(bl.numpyro_nuts.seconds, 1)} s including compilation, min ESS ${num(bl.numpyro_nuts.min_ess_beta, 0)}.` : ""}</p>`)}
      </div>`;
    const canvas = p.querySelector("#lab-c");
    lab = { T: B.TARGETS.gaussian, kind: "mh", x: 0, y: 0, draws: [], acc: 0, tries: 0, div: 0, rng: B.makeRng(11), timer: null, bg: null, gibbsAxis: 0 };
    const help = { mh: "Each step proposes a random move (grey) and accepts it with probability min(1, density ratio). Small steps accept almost always but crawl; large steps get rejected. Try the correlated Gaussian with step 0.5 and 2.",
                   gibbs: "Moves one coordinate at a time from its exact conditional distribution - always accepted, but it zig-zags along a narrow ridge. On the funnel the v-step is a Metropolis step (its conditional is not a standard distribution).",
                   hmc: "Simulates a particle rolling on the negative log-density with a random momentum (blue path = leapfrog steps), then accepts with min(1, e^-dH). Long, directed moves. Leapfrog is only stable for steps below about twice the narrowest standard deviation of the target (0.45 for this Gaussian): try 0.5 and every trajectory diverges (red). In the funnel's neck even small steps diverge - the reason hierarchical models get re-parameterised." };
    const DEFAULT_STEP = { mh: { gaussian: 0.5, banana: 1.0, funnel: 1.0 }, gibbs: { gaussian: 0.5, banana: 1.0, funnel: 1.0 },
                           hmc: { gaussian: 0.15, banana: 0.2, funnel: 0.25 } };
    function applyDefaults() {
      const t = p.querySelector("#lab-t").value, k = p.querySelector("#lab-s").value;
      p.querySelector("#lab-step").value = DEFAULT_STEP[k][t];
      if (k === "hmc") p.querySelector("#lab-L").value = 20;
    }
    function resetLab() {
      lab.T = B.TARGETS[p.querySelector("#lab-t").value]; lab.kind = p.querySelector("#lab-s").value;
      [lab.x, lab.y] = lab.T.start; lab.draws = []; lab.acc = 0; lab.tries = 0; lab.div = 0; lab.rng = B.makeRng(11);
      lab.bg = C.densityCanvas(canvas, lab.T);
      lab.base = lab.bg.ctx.getImageData(0, 0, canvas.width, canvas.height);
      p.querySelector("#lab-help").textContent = help[lab.kind];
      drawLab(null);
    }
    function oneStep() {
      const step = +p.querySelector("#lab-step").value, L = Math.max(1, Math.round(+p.querySelector("#lab-L").value));
      let info = null;
      lab.tries++;
      if (lab.kind === "mh") { info = B.mhStep(lab.T, lab.x, lab.y, step, lab.rng); if (info.accepted) lab.acc++; [lab.x, lab.y] = [info.x, info.y]; }
      else if (lab.kind === "gibbs") {
        if (!lab.T.gibbs) { info = B.mhStep(lab.T, lab.x, lab.y, step, lab.rng); if (info.accepted) lab.acc++; [lab.x, lab.y] = [info.x, info.y]; }
        else { const prev = [lab.x, lab.y]; [lab.x, lab.y] = lab.T.gibbs(lab.x, lab.y, lab.gibbsAxis, lab.rng); lab.gibbsAxis = 1 - lab.gibbsAxis; lab.acc++; info = { seg: [prev, [lab.x, lab.y]] }; }
      } else { info = B.hmcStep(lab.T, lab.x, lab.y, step, L, lab.rng); if (info.accepted) lab.acc++; if (info.divergent) lab.div++; [lab.x, lab.y] = [info.x, info.y]; }
      lab.draws.push([lab.x, lab.y]);
      return info;
    }
    function drawLab(info) {
      const ctx = lab.bg.ctx;
      ctx.putImageData(lab.base, 0, 0);
      const ink = getComputedStyle(root).getPropertyValue("--bec-ink").trim() || "#1a1a18";
      ctx.fillStyle = ink; ctx.globalAlpha = 0.55;
      lab.draws.slice(-3000).forEach(([x, y]) => { const [px, py] = lab.bg.toPx(x, y); ctx.fillRect(px - 1, py - 1, 2.5, 2.5); });
      ctx.globalAlpha = 1;
      if (info && info.path) {
        ctx.strokeStyle = info.divergent ? "#e34948" : "#2a78d6"; ctx.lineWidth = 2; ctx.beginPath();
        info.path.forEach(([x, y], i) => { const [px, py] = lab.bg.toPx(x, y); if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); });
        ctx.stroke();
      }
      if (info && info.proposal) {
        const [px, py] = lab.bg.toPx(info.proposal[0], info.proposal[1]);
        ctx.strokeStyle = info.accepted ? "#1baf7a" : "#898781"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.stroke();
      }
      const [cx, cy] = lab.bg.toPx(lab.x, lab.y);
      ctx.fillStyle = "#eb6834"; ctx.beginPath(); ctx.arc(cx, cy, 6, 0, 2 * Math.PI); ctx.fill();
      const xs = lab.draws.map(d => d[0]), ys = lab.draws.map(d => d[1]);
      p.querySelector("#lab-stats").innerHTML = `<table class="bec-table"><tbody>
        <tr><td>draws</td><td class="num">${lab.draws.length}</td></tr>
        <tr><td>acceptance</td><td class="num">${lab.tries ? pct(lab.acc / lab.tries) : "-"}</td></tr>
        <tr><td>ESS (x / y)</td><td class="num">${xs.length > 50 ? B.essOneChain(xs).toFixed(0) + " / " + B.essOneChain(ys).toFixed(0) : "-"}</td></tr>
        <tr><td>divergences</td><td class="num">${lab.div}</td></tr>
        <tr><td>mean x / y</td><td class="num">${xs.length ? B.mean(xs).toFixed(2) + " / " + B.mean(ys).toFixed(2) : "-"}</td></tr></tbody></table>`;
      if (xs.length > 5) {
        const tail = xs.slice(-300);
        C.line(p.querySelector("#lab-trace"), { series: [{ name: "x trace", x: tail.map((_, i) => i), y: tail, color: C.color(1) }], height: 150, xfmt: v => String(Math.round(v)), yfmt: v => v.toFixed(1), margin: { l: 40 } });
      }
    }
    p.querySelector("#lab-t").addEventListener("change", () => { stopLab(); applyDefaults(); resetLab(); });
    p.querySelector("#lab-s").addEventListener("change", () => { stopLab(); applyDefaults(); resetLab(); });
    p.querySelector("#lab-reset").addEventListener("click", () => { stopLab(); resetLab(); });
    p.querySelector("#lab-stepbtn").addEventListener("click", () => drawLab(oneStep()));
    p.querySelector("#lab-run").addEventListener("click", e => {
      if (lab.timer) { stopLab(); e.target.textContent = "Run"; return; }
      e.target.textContent = "Pause";
      lab.timer = setInterval(() => { let info = null; for (let k = 0; k < (lab.kind === "hmc" ? 1 : 4); k++) info = oneStep(); drawLab(info); if (lab.draws.length > 4000) { stopLab(); e.target.textContent = "Run"; } }, 60);
    });
    resetLab();
    if (bl.hmc) {
      const f = bl.hmc.features || [];
      const series = [["own HMC", bl.hmc, C.color(1)], ["NumPyro NUTS", bl.numpyro_nuts, C.color(2)], ["Laplace (no sector effects)", bl.laplace_no_sector_effects, C.color(3)]].filter(s => s[1]);
      C.vbars(p.querySelector("#lab-beta"), { cats: f.map(x => x.replace(/_/g, " ")), series: series.map(([n, v, col]) => ({ name: n, values: v.beta_mean, color: col })), yfmt: v => v.toFixed(2), height: 240, ymin: -0.3 });
    }
  }

  // ------------------------------------------------------------------------------------------ sensitivity
  function sensitivity(p) {
    const c = company();
    const opts = [["eps_gaap", "EPS (GAAP)"], ["revenue", "Revenue"], ["operating_margin", "Operating margin"], ["fcf", "Free cash flow"]];
    p.innerHTML = `
      <div class="bec-row"><label>Outcome <select id="sens-t">${opts.map(([k, v]) => `<option value="${k}" ${k === state.sensTarget ? "selected" : ""}>${v}</option>`).join("")}</select></label>
        <span class="bec-note">computed live from the current simulator settings (${state.n.toLocaleString()} scenarios)</span></div>
      <div class="bec-grid bec-grid--even">
        <section class="bec-card"><div class="bec-card__head"><h3>Tornado: outcome when a driver is low vs high</h3><span class="bec-note">mean in the driver's top decile minus bottom decile</span></div><div class="bec-plot" id="sens-tor"></div></section>
        <section class="bec-card"><div class="bec-card__head"><h3>Share of variance explained</h3><span class="bec-note">correlation ratio &eta;&sup2; = var(E[Y | driver]) / var(Y)</span></div><div class="bec-plot" id="sens-eta"></div></section>
      </div>
      ${card("Driver innovation correlations (copula)", `estimated from ${c.corr_n ?? "?"} common quarters, shrunk toward zero with weight n / (n + 20)`, `<div class="bec-plot" id="sens-heat"></div>
        <p class="bec-note">Rows/columns: ${c.driver_order.map((d, i) => `${i + 1} = ${DRIVER_LABEL[d] || d}`).join("; ")}. &eta;&sup2; includes effects that travel through correlated drivers, so shares need not sum to one.</p>`)}`;
    const draw = () => {
      const y = state.out[state.sensTarget];
      const rows = B.sensitivity(state.sim, y, c.driver_order);
      const fmt = v => fmtMeasure(state.sensTarget === "operating_margin" ? "operating_margin" : state.sensTarget, v);
      C.hbars(p.querySelector("#sens-tor"), { rows: rows.map(r => ({ label: (DRIVER_LABEL[r.driver] || r.driver).split(" (")[0], value: r.swing, color: r.swing >= 0 ? "var(--s1)" : "var(--s8)",
        note: `low decile ${fmt(r.low)}; high decile ${fmt(r.high)}` })), fmt, labelWidth: 150 });
      const eta = rows.slice().sort((a, b) => b.eta2 - a.eta2);
      C.hbars(p.querySelector("#sens-eta"), { rows: eta.map(r => ({ label: (DRIVER_LABEL[r.driver] || r.driver).split(" (")[0], value: r.eta2, color: "var(--s1)", note: `Spearman ${r.spearman.toFixed(2)}` })), fmt: v => pct(v, 0), xmin: 0, labelWidth: 150 });
    };
    p.querySelector("#sens-t").addEventListener("change", e => { state.sensTarget = e.target.value; draw(); });
    draw();
    C.heatmap(p.querySelector("#sens-heat"), { matrix: c.corr, labels: c.driver_order.map(d => (DRIVER_LABEL[d] || d).split(" (")[0]) });
  }

  // ------------------------------------------------------------------------------------- history & reactions
  const GML = { G0: "G0 one third each", G1: "G1 pooled S&P 500 mix", G2: "G2 company only", G3: "G3 hierarchical Dirichlet",
                G4: "G4 ordered logit + HMC", G5: "G5 multinomial logit (sklearn)" };
  function guidanceHTML(g) {
    const te = (g.periods || {}).test;
    if (!te) return "";
    const ms = Object.keys(te), best = ms.reduce((a, b) => (te[b].log_loss < te[a].log_loss ? b : a));
    const hy = g.hypotheses || {}, tr = ((g.descriptive || {}).transitions || {}).test;
    const conc = (g.g3_hyper || []).filter(f => f.year >= 2019 && f.year <= 2025).map(f => f.concentration);
    const hrow = (id, x) => x ? `<li><b>${id}</b> ${h(x.claim)}: ${num(x.estimate, 4)} [${num(x.lo, 4)}, ${num(x.hi, 4)}],
      Holm p ${x.p_holm < 0.001 ? "&lt; 0.001" : num(x.p_holm, 4)} - ${verdict(x.supported)}</li>` : "";
    const sel = m => {
      const c = g.selection[m] && g.selection[m].chosen;
      if (!c || c === "hmc" || c === "-") return "";
      return ` <span class="bec-note">(${m === "G5" ? "C = " + (+c) : c === "None" ? "no discounting" : (+c) + "-year half-life"})</span>`;
    };
    return `<div class="bec-grid bec-grid--even">
      ${card("Guidance revisions: lower, maintain or raise? (section I)", `pre-registered addendum; ${te.G0.n.toLocaleString()} test-period updates, 2019-2025`, `
        <table class="bec-table"><thead><tr><th>Model</th><th>log loss</th><th>Brier</th><th>accuracy</th><th>ECE raise</th><th>ECE lower</th></tr></thead><tbody>
        ${ms.map(m => `<tr><td>${m === best ? "<b>" + GML[m] + "</b>" : GML[m]}${sel(m)}</td><td class="num">${num(te[m].log_loss, 4)}</td><td class="num">${num(te[m].brier, 4)}</td>
          <td class="num">${pct(te[m].accuracy)}</td><td class="num">${num(te[m].ece_raise, 3)}</td><td class="num">${num(te[m].ece_lower, 3)}</td></tr>`).join("")}
        </tbody></table><ul class="bec-list">${hrow("HG1", hy.HG1)}${hrow("HG2", hy.HG2)}</ul>
        <p class="bec-note">Companies have guidance habits: on the test years a raise was followed by another raise
        ${tr ? pct(tr.after.raise.raise, 0) : ""} of the time, against ${pct(te.G0.share_raise, 0)} overall. Both pre-registered steps held - pooling companies
        hierarchically beats one market-wide mix (HG1), and analysts' revisions add to the habit (HG2) - but two simpler choices did better still: a
        company's own record without pooling (G2; the fitted prior was worth ${conc.length ? Math.round(Math.min(...conc)) + "-" + Math.round(Math.max(...conc)) : "many"} updates, too strong), and a multinomial model without the
        ordering (G5). Analysts' up/down revisions act as a scale from cut to raise, while a company's habit and beat rate make raises likelier
        without making cuts rarer, and size makes cuts rarer without making raises likelier - one slope per feature cannot say that (exploratory).</p>`)}
      <section class="bec-card"><div class="bec-card__head"><h3>How S&amp;P 500 companies update full-year EPS guidance</h3><span class="bec-note">share of updates by year (midpoint change beyond half a cent)</span></div>
        <div class="bec-plot" id="hist-guide"></div>
        ${tr ? `<table class="bec-table"><thead><tr><th>After a...</th><th>next: lower</th><th>maintain</th><th>raise</th><th>n</th></tr></thead><tbody>
          ${GLAB.map(l => { const r = tr.after[l]; return `<tr><td>${l}</td><td class="num">${pct(r.lower)}</td><td class="num">${pct(r.maintain)}</td><td class="num">${pct(r.raise)}</td><td class="num">${r.n}</td></tr>`; }).join("")}
          </tbody></table><p class="bec-note">Test years, descriptive: the company's previous update vs this one.</p>` : ""}</section>
    </div>`;
  }
  const GPL = { main: "pre-registered: G5, CAR[0,+1] winsorised", car_m1_1: "CAR[-1,+1]", unwinsorised: "unwinsorised CAR[0,+1]",
                own_news_controls: "+ the quarter's EPS and revenue surprises", G2_own_record_only: "E[d] from G2 (own record only)",
                G4_ordered_logit: "E[d] from G4 (ordered logit)", excluding_2008_2009: "excluding 2008-2009" };
  const GPP = { "2005_2014": "2005-2014", validation_2015_2018: "2015-2018 (validation)", test_2019_2025: "2019-2025 (test)",
                pooled_2005_2025: "pooled 2005-2025" };
  function pricingHTML(gp, ge) {
    const m = gp.main, rob = gp.robustness || {}, de = gp.descriptive || {};
    if (!m) return "";
    ge = ge || {};
    const hy = Object.assign({}, gp.hypotheses || {}, ge.hypotheses || {}), robE = ge.robustness || {}, deE = ge.descriptive || {};
    const cal = ge.calibration || {}, per = Object.entries(ge.by_period || {}).filter(([k]) => GPP[k]);
    const po = ge.pooled, pc = cal.pooled_2005_2025;
    const fx = (v, d) => (v !== 0 && Math.abs(v) < 0.5 * 10 ** -d ? num(v, d + 1) : num(v, d));   // -0.003, not -0.00
    const ci = (x, d) => `${fx(x.estimate, d)} <span class="bec-note">[${fx(x.lo, d)}, ${fx(x.hi, d)}]</span>`;
    const hrow = (id, x) => x ? `<li><b>${id}</b> ${h(x.claim)}: ${fx(x.estimate, 2)} [${fx(x.lo, 2)}, ${fx(x.hi, 2)}] pp,
      Holm p ${x.p_holm < 0.001 ? "&lt; 0.001" : num(x.p_holm, 3)} - ${verdict(x.supported)}</li>` : "";
    const rkeys = Object.keys(GPL).filter(k => k !== "main" && (rob[k] || robE[k]));
    const bcell = r => r ? `<td class="num">${ci(r.b_e, 2)}</td>` : `<td class="num">-</td>`;
    const groups = [["2005-2014", deE.quintiles || [], deE.trading_rule], ["2019-2025", (de.quintiles || {}).test || [], de.trading_rule]]
      .filter(([, q]) => q.length);
    const qrow = r => `<tr><td>${r.quintile}</td><td class="num">${num(r.mean_expected_direction, 2)}</td><td class="num">${pct(r.share_raise, 0)}</td>
      <td class="num">${pct(r.share_lower, 0)}</td><td class="num">${num(r.mean_car, 2)}% <span class="bec-note">&plusmn; ${num(r.se_car, 2)}</span></td>
      <td class="num">${pct(r.implied_rev_share_up, 0)}</td><td class="num">${r.n.toLocaleString()}</td></tr>`;
    return `
      ${card("Is the predictable part of a revision priced? (section J)", "addenda 2 and 3; CAR in percentage points per unit of direction", `
        <p class="bec-note">CAR = a + b<sub>e</sub> E[d] + b<sub>u</sub> (d - E[d]), with d = -1 / 0 / +1 for lower / maintain / raise and
        E[d] = P(raise) - P(lower) from the forecast made three days before. If the market already knows the predictable part, b<sub>e</sub> = 0;
        if it ignored it, b<sub>e</sub> = b<sub>u</sub>. Share anticipated = 1 - b<sub>e</sub> / b<sub>u</sub>.</p>
        ${po ? `<p><b>Pooled 2005-2025</b> (${po.n.toLocaleString()} updates, the pre-registered headline): the surprise moves the price by
        ${num(po.b_u.estimate, 2)} pp per unit [${num(po.b_u.lo, 2)}, ${num(po.b_u.hi, 2)}], the predictable part by ${num(po.b_e.estimate, 2)}
        [${num(po.b_e.lo, 2)}, ${num(po.b_e.hi, 2)}]: ${po.b_e.hi < 0 ? "priced, if anything slightly more than priced" : po.b_e.lo > 0 ? "not fully priced" : "priced"}.</p>` : ""}
        ${per.length ? `<table class="bec-table"><thead><tr><th>Period</th><th>b<sub>e</sub> predictable</th><th>b<sub>u</sub> surprise</th><th>anticipated</th>
          <th>calibration slope k</th><th>g, slope of CAR on E[d]</th></tr></thead><tbody>
          ${per.map(([k, r]) => { const c = cal[k] || {}; return `<tr><td>${k === "pooled_2005_2025" ? "<b>" + GPP[k] + "</b>" : GPP[k]}
            <span class="bec-note">n ${r.n.toLocaleString()}</span></td><td class="num">${ci(r.b_e, 2)}</td><td class="num">${num(r.b_u.estimate, 2)}</td>
            <td class="num">${pct(r.anticipated.estimate, 0)}</td><td class="num">${c.slope ? num(c.slope.estimate, 2) : "-"}</td>
            <td class="num">${c.gap ? ci(c.gap, 2) : "-"}</td></tr>`; }).join("")}
          </tbody></table>` : ""}
        <ul class="bec-list">${["HJ1", "HJ2", "HJ3", "HJ4"].map(k => hrow(k, hy[k])).join("")}</ul>
        ${pc ? `<p class="bec-note">A timid forecast makes b<sub>e</sub> negative by itself. Least squares gives exactly
        b<sub>e</sub> = b<sub>u</sub> (1 - k) + g, where k is the forecast's calibration slope (realised direction on E[d]) and g the slope of the
        return on E[d] alone; a market that prices what it knows has g = 0. Pooled, G5 is a little ${pc.slope.estimate > 1 ? "timid" : "bold"}
        (k = ${num(pc.slope.estimate, 2)}), which accounts for ${num(pc.b_e_implied_by_calibration.estimate, 2)} of b<sub>e</sub>; the rest,
        g = ${num(pc.gap.estimate, 2)} [${num(pc.gap.lo, 2)}, ${num(pc.gap.hi, 2)}], is the part calibration does not explain.
        ${hy.HJ3 ? `On 2005-2014 alone b<sub>e</sub> ${hy.HJ3.supported ? "differs from zero (HJ3)" : "is not distinguishable from zero (HJ3)"}.` : ""}</p>` : ""}`)}
    <div class="bec-grid bec-grid--even">
      ${card("Robustness of b<sub>e</sub>", "every check fixed in the addenda before the run", `
        <table class="bec-table"><thead><tr><th>Specification</th><th>2005-2014</th><th>2019-2025</th></tr></thead><tbody>
        <tr><td><b>${GPL.main}</b></td>${bcell(ge.main)}${bcell(m)}</tr>
        ${rkeys.map(k => `<tr><td>${GPL[k]}</td>${bcell(robE[k])}${bcell(rob[k])}</tr>`).join("")}
        </tbody></table>
        ${robE.own_news_controls && rob.own_news_controls ? `<p class="bec-note">With the quarter's own EPS and revenue surprises held fixed, b<sub>e</sub>
        is ${num(robE.own_news_controls.b_e.estimate, 2)} and ${num(rob.own_news_controls.b_e.estimate, 2)}. On 2005-2014, E[d] from the company's own
        record alone (G2) gives ${robE.G2_own_record_only ? num(robE.G2_own_record_only.b_e.estimate, 2) : "-"} and dropping 2008-2009 gives
        ${robE.excluding_2008_2009 ? num(robE.excluding_2008_2009.b_e.estimate, 2) : "-"}. Raises and cuts separately are too noisy to say which side
        carries the sign.</p>` : ""}`)}
      <section class="bec-card"><div class="bec-card__head"><h3>Announcement return by expected direction</h3><span class="bec-note">quintiles of E[d] from lowest (Q1) to highest (Q5), cutoffs from the 2015-2018 forecasts</span></div>
        <div class="bec-plot" id="hist-pricing"></div>
        <p class="bec-note">Long the top quintile and short the bottom one against the S&amp;P 500 over the two reaction days (descriptive, not a hypothesis):
        ${groups.filter(([, , t]) => t).map(([lab, , t]) => `${lab}: ${(t.n_trades || 0).toLocaleString()} trades, net Sharpe ${num(t.sharpe_net, 2)}
        (Newey-West t ${num(t.nw_t, 2)}), gross ${num(t.sharpe_gross, 2)}`).join("; ")}.</p></section>
    </div>
      ${card("Quintiles of the expected direction", "consensus above prior guidance: the analysts' forecast at the announcement already sits above the last guidance", `
        <table class="bec-table"><thead><tr><th>Quintile</th><th>E[d]</th><th>raised</th><th>lowered</th><th>CAR[0,+1]</th><th>consensus above prior guidance</th><th>n</th></tr></thead><tbody>
        ${groups.map(([lab, q]) => `<tr><td colspan="7"><b>${lab}</b></td></tr>${q.map(qrow).join("")}`).join("")}
        </tbody></table>`)}`;
  }
  const TKL = { "match within +-1 day": "filing within &plusmn;1 day of the I/B/E/S date", "CAR[-1,+1]": "CAR[-1,+1] instead of CAR[0,+1]",
                "R1 normal regression": "R1 (normal errors) instead of R2", "positive and negative shares": "positive and negative word shares (two terms)",
                "fit 2004-2014, score 2015-2018": "fitted 2004-2014, scored 2015-2018", "uncleaned text": "uncleaned text (tables and boilerplate kept)",
                "excluding the exploratory study's companies": "without the exploratory study's semiconductor companies" };
  function toneHTML(t, mt) {
    const v = t.variants || {}, hy = t.hypotheses || {}, f = t.sample_flow || {}, rob = t.robustness || {}, co = t.correlations_with_net_tone || {};
    const a = v["numbers only"], b = v["numbers + tone"], ab = v["numbers + abnormal tone"];
    if (!a || !b) return "";
    const sgn = x => (x >= 0 ? "+" : "");
    const bp = c => c ? `${sgn(c.per_sd_bp)}${c.per_sd_bp.toFixed(1)} bp <span class="bec-note">[${(c.lo * 1e4).toFixed(1)}, ${(c.hi * 1e4).toFixed(1)}]</span>` : "-";
    const gain = (x, d = 5) => (x && Number.isFinite(x.estimate) ? `${sgn(x.estimate)}${num(x.estimate, d)} <span class="bec-note">[${num(x.lo, d)}, ${num(x.hi, d)}]</span>` : "n/a");
    const ppR2 = x => (Number.isFinite(x) ? `${sgn(x)}${(x * 100).toFixed(2)} pp` : "n/a");
    const hp = x => (x.p_holm < 0.001 ? "&lt; 0.001" : num(x.p_holm, x.p_holm < 0.01 ? 4 : 3));
    const hrow = (id, x, txt) => (x ? `<li><b>${id}</b> ${h(x.claim)}: ${txt}, Holm p ${hp(x)} - ${verdict(x.supported)}</li>` : "");
    const coef = (x, k) => ((x || {})[k] || null);
    const vrow = (lab, x, k) => `<tr><td>${lab}</td><td class="num">${num(x.test_log_score, 5)}</td><td class="num">${pct(x.oos_r2, 2)}</td>
      <td class="num">${k ? bp(coef(x.coef_train, k)) : "-"}</td><td class="num">${k ? bp(coef(x.coef_full_sample, k)) : "-"}</td>
      <td class="num">${k ? bp(coef(x.coef_test_refit, k)) : "-"}</td></tr>`;
    const rrow = (lab, n, g, r2, c) => `<tr><td>${lab}</td><td class="num">${(n || 0).toLocaleString()}</td><td class="num">${gain(g)}</td>
      <td class="num">${ppR2(r2)}</td><td class="num">${c}</td></tr>`;
    const robC = r => { const ct = r.coef_train || {}; return ct.tone ? bp(ct.tone) :
      ct.pos && ct.neg ? `pos ${sgn(ct.pos.per_sd_bp)}${ct.pos.per_sd_bp.toFixed(1)}, neg ${sgn(ct.neg.per_sd_bp)}${ct.neg.per_sd_bp.toFixed(1)} bp` : "-"; };
    const any = ["HT1", "HT2", "HT3"].some(k => hy[k] && hy[k].supported);
    const ms = (mt && mt.match_rate) ? `${pct(mt.match_rate, 1)} of the ${mt.announcements.toLocaleString()} announcements were matched to an
      8-K item 2.02 filed between ${-mt.window_days[0]} days before and ${mt.window_days[1]} days after the I/B/E/S date (${mt.gap_days && mt.gap_days["0"] ?
      pct(mt.gap_days["0"] / mt.matched, 0) + " on the same day" : ""}); ` : "";
    return `
      ${card("Management tone in every S&amp;P 500 earnings release (section K)", `pre-registered addendum 4; ${(f.test || 0).toLocaleString()} test-period announcements, 2019-2025`, `
        <p class="bec-note">Does the tone of the press release move the price once the numbers and guidance are known? The reaction model R2
        (Student-t regression on the surprises, guidance and controls) is fitted on 23 August 2004 to 2018 with and without the release's
        Loughran-McDonald net tone, standardised on the training years, and scored on 2019-2025 conditional on the realised news.
        Abnormal tone is the release's tone minus the mean of the company's earlier releases (at least four).</p>
        <table class="bec-table"><thead><tr><th>Reaction model</th><th>test log score</th><th>out-of-sample R&sup2;</th><th>tone per sd, fitted 2004-2018</th>
          <th>full sample</th><th>refit on 2019-2025</th></tr></thead><tbody>
          ${vrow("numbers only (R2)", a, null)}${vrow("numbers + net tone", b, "tone")}${ab ? vrow("numbers + abnormal tone", ab, "abn_tone") : ""}
        </tbody></table>
        <ul class="bec-list">
          ${hrow("HT1", hy.HT1, "log-score gain " + gain(hy.HT1))}
          ${hrow("HT2", hy.HT2, "out-of-sample R&sup2; gain " + ppR2(hy.HT2 && hy.HT2.r2_gain) + (hy.HT2 && Number.isFinite(hy.HT2.r2_gain_lo) ?
            ` <span class="bec-note">[${ppR2(hy.HT2.r2_gain_lo)}, ${ppR2(hy.HT2.r2_gain_hi)}]</span>` : ""))}
          ${hrow("HT3", hy.HT3, "log-score gain " + gain(hy.HT3))}
        </ul>
        <p class="bec-note">${any ? `Tone adds to the reaction model out of sample on the pre-registered test, by a small margin: out-of-sample
          R&sup2; ${pct(a.oos_r2, 2)} without it, ${pct(b.oos_r2, 2)} with it.` :
          "None of the three pre-registered tests finds an out-of-sample gain from tone once the numbers and guidance are in."}
        Net tone correlates ${num(co.eps_surprise, 2)} with the EPS surprise, ${num(co.revenue_surprise, 2)} with the revenue surprise,
        ${num(co.next_quarter_revenue_guidance, 2)} with next-quarter revenue guidance against consensus and ${num(co.fiscal_year_eps_guidance, 2)}
        with full-year EPS guidance against consensus. Weekly block bootstrap, Holm across HT1-HT3.</p>`)}
      <div class="bec-grid bec-grid--even">
        ${card("Robustness of the tone gain", "net tone vs numbers only; every check fixed in addendum 4 before the run", `
          <table class="bec-table"><thead><tr><th>Specification</th><th>test n</th><th>log-score gain</th><th>R&sup2; gain</th><th>tone per sd</th></tr></thead><tbody>
          ${rrow("<b>pre-registered: net tone, CAR[0,+1], R2</b>", f.test, hy.HT1, hy.HT2 && hy.HT2.r2_gain, bp(coef(b.coef_train, "tone")))}
          ${Object.entries(rob).map(([k, r]) => rrow(TKL[k] || h(k), r.n_test, r.log_score_gain, r.r2_gain, robC(r))).join("")}
          </tbody></table>
          <p class="bec-note">${ms}${(f.matched_with_release_text || 0).toLocaleString()} had a press release in the filing and
          ${(f.analysed || 0).toLocaleString()} announcements from ${(f.companies || 0).toLocaleString()} companies (releases of at least 100 words,
          full reaction features) are analysed: ${(f.train || 0).toLocaleString()} fitted, ${(f.test || 0).toLocaleString()} scored.
          The fitted-2004-2014 row scores 2015-2018 instead of the test years.</p>`)}
        <section class="bec-card"><div class="bec-card__head"><h3>Announcement return by tone decile</h3><span class="bec-note">test years; decile cutoffs from the training years</span></div>
          <div class="bec-plot" id="hist-tone-dec"></div>
          <p class="bec-note">Residual = CAR[0,+1] minus the numbers-only model's predictive mean: what tone would have to explain.</p></section>
      </div>
      ${card("Tone of S&amp;P 500 earnings releases by year", "mean Loughran-McDonald net tone (positive minus negative words, % of words) of the analysed releases", `<div class="bec-plot" id="hist-tone-year"></div>`)}`;
  }
  function history(p) {
    const beat = R.beat || {}, sr = R.surprise || {}, rx = R.reaction, dc = R.decision;
    const years = (beat.eps_beat || {}).by_year || [];
    p.innerHTML = `
      <div class="bec-grid bec-grid--even">
        <section class="bec-card"><div class="bec-card__head"><h3>How often S&amp;P 500 companies beat</h3><span class="bec-note">share of announcements above the I/B/E/S consensus mean</span></div><div class="bec-plot" id="hist-beat"></div></section>
        <section class="bec-card"><div class="bec-card__head"><h3>Price response to the EPS surprise</h3><span class="bec-note">CAR[0,+1] vs surprise / price, other news at zero; 90% band</span></div><div class="bec-plot" id="hist-curve"></div></section>
      </div>
      <div class="bec-grid bec-grid--even">
        ${card("Surprise distributions on the test years", "lower CRPS is better; coverage should match the nominal level", `<table class="bec-table"><thead><tr><th>Surprise</th><th>Model</th><th>CRPS</th><th>log score</th><th>80% cover</th><th>95% cover</th><th>PIT KS</th></tr></thead><tbody>
          ${Object.entries(sr).map(([k, v]) => Object.entries(v.periods.test || {}).map(([m, s]) => `<tr><td>${{ rev: "revenue (%)", eps: "EPS / price", gm: "gross margin (pp)" }[k]}</td><td>${m}</td><td class="num">${num(s.crps, 5)}</td><td class="num">${num(s.log_score, 3)}</td><td class="num">${pct(s.cover80)}</td><td class="num">${pct(s.cover95)}</td><td class="num">${num(s.pit_ks, 3)}</td></tr>`).join("")).join("")}
          </tbody></table><p class="bec-note">S0 pooled normal, S1 pooled Student-t, S2 hierarchical Student-t (company location and scale shrunk toward the population).</p>`)}
        <section class="bec-card"><div class="bec-card__head"><h3>What moves the announcement return</h3><span class="bec-note">standardised effect (coefficient x feature sd), Student-t regression</span></div><div class="bec-plot" id="hist-coef"></div></section>
      </div>
      <div class="bec-grid bec-grid--even">
        <section class="bec-card"><div class="bec-card__head"><h3>Trading on the forecasts (test years, after costs)</h3><span class="bec-note">cumulative daily book return</span></div><div class="bec-plot" id="hist-cum"></div></section>
        <section class="bec-card"><div class="bec-card__head"><h3>Expected vs realised announcement return</h3><span class="bec-note">deciles of the probabilistic forecast (F2)</span></div><div class="bec-plot" id="hist-dec"></div></section>
      </div>
      ${R.drivers ? card("History-only driver model vs consensus (exploratory)", `revenue, ${R.drivers.n.toLocaleString()} test-period announcements`, `<table class="bec-table"><thead><tr><th>Forecast</th><th>CRPS</th><th>mean abs. error</th></tr></thead><tbody>
        <tr><td>Bayesian driver model, history only</td><td class="num">${num(R.drivers.mean_crps.crps_driver, 4)}</td><td class="num">${num(R.drivers.mean_abs_error_pct_points.ae_driver, 2)} pp</td></tr>
        <tr><td>Consensus (point)</td><td class="num">-</td><td class="num">${num(R.drivers.mean_abs_error_pct_points.ae_consensus, 2)} pp</td></tr>
        <tr><td>Consensus + hierarchical surprise (S2)</td><td class="num"><b>${num(R.drivers.mean_crps.crps_consensus_s2, 4)}</b></td><td class="num"><b>${num(R.drivers.mean_abs_error_pct_points.ae_s2, 2)} pp</b></td></tr>
        <tr><td>Precision-weighted fusion of the two</td><td class="num">${num(R.drivers.mean_crps.crps_fusion, 4)}</td><td class="num">-</td></tr></tbody></table>
        <p class="bec-note">The history-only model is about three times worse than consensus, and fusing it in hurts: its own posterior variance understates its real
        error, so precision weighting gives it ${pct(R.drivers.mean_weight_on_driver_in_fusion, 0)} of the weight. Forecast combination needs error variances measured out of sample.
        That is why the simulator anchors on guidance or consensus and uses the drivers to explain <i>why</i>.</p>`) : ""}
      ${R.tone ? card("Management commentary: press-release tone (exploratory)", `${R.tone.n_events.toLocaleString()} announcements, ${R.tone.companies} semiconductor companies`, `<table class="bec-table"><thead><tr><th>Reaction model</th><th>test log score</th><th>out-of-sample R&sup2;</th><th>tone effect per sd (full sample)</th></tr></thead><tbody>
        ${Object.entries(R.tone.variants).map(([k, v]) => { const c = v.coef_full_sample.tone || v.coef_full_sample.abn_tone; return `<tr><td>${h(k)}</td><td class="num">${num(v.test_log_score, 4)}</td><td class="num">${pct(v.oos_r2, 2)}</td><td class="num">${c ? (c.per_sd_bp >= 0 ? "+" : "") + c.per_sd_bp.toFixed(0) + " bp [" + (c.lo * 1e4).toFixed(0) + ", " + (c.hi * 1e4).toFixed(0) + "]" : "-"}</td></tr>`; }).join("")}
        </tbody></table><p class="bec-note">Loughran-McDonald net tone = 100 x (positive - negative words) / words, after removing table rows, contact lines and
        safe-harbour text. Tone is almost uncorrelated with the surprises (${num(R.tone.corr_tone_eps_surprise, 2)}) but adds nothing out of sample
        (log-score gain ${num(R.tone.log_score_gain_tone.estimate, 4)} [${num(R.tone.log_score_gain_tone.lo, 4)}, ${num(R.tone.log_score_gain_tone.hi, 4)}]).
        ${R.tone_sp500 ? "Section K repeats the test, pre-registered, on every S&amp;P 500 release." : ""}</p>`) : ""}
      ${R.tone_sp500 ? toneHTML(R.tone_sp500, R.release_match) : ""}
      ${R.guidance ? guidanceHTML(R.guidance) : ""}
      ${R.guidance_pricing ? pricingHTML(R.guidance_pricing, R.guidance_pricing_early) : ""}
      ${dc ? card("Decision test", "", `<table class="bec-table"><thead><tr><th>Strategy</th><th>trades</th><th>net Sharpe</th><th>Newey-West t</th><th>hit rate</th><th>mean net / trade</th></tr></thead><tbody>
        ${Object.entries(dc.strategies).map(([k, v]) => `<tr><td>${{ F0: "F0 long every announcer", F1: "F1 point forecast", F2: "F2 probabilistic, quarter-Kelly" }[k]}</td><td class="num">${v.n_trades}</td><td class="num">${num(v.sharpe_net, 2)}</td><td class="num">${num(v.nw_t, 2)}</td><td class="num">${pct(v.hit_rate)}</td><td class="num">${(v.mean_event_net * 1e4).toFixed(1)} bp</td></tr>`).join("")}
        </tbody></table><p class="bec-note">Round-trip cost: 2 x (quoted half-spread + 2 bp), mean ${(dc.mean_cost * 1e4).toFixed(1)} bp. Correlation between expected and realised returns: ${num(dc.expected_vs_realised.corr_exp_ret_car, 3)}.</p>`) : ""}`;
    if (years.length) {
      const full = R.base_rates_by_year;
      const by = t => (full && full[t] ? full[t] : ((beat[t] || {}).by_year || []));
      C.line(p.querySelector("#hist-beat"), { series: [
        { name: "EPS beat", x: by("eps_beat").map(r => r.year), y: by("eps_beat").map(r => r.base_rate), color: C.color(1) },
        { name: "revenue beat", x: by("rev_beat").map(r => r.year), y: by("rev_beat").map(r => r.base_rate), color: C.color(2) },
        { name: "EBITDA beat", x: by("ebitda_beat").map(r => r.year), y: by("ebitda_beat").map(r => r.base_rate), color: C.color(3) },
        { name: "gross-margin miss", x: by("gm_miss").map(r => r.year), y: by("gm_miss").map(r => r.base_rate), color: C.color(4) }],
        xfmt: v => String(Math.round(v)), yfmt: v => pct(v, 0), height: 240 });
    }
    if (rx) {
      const cv = rx.eps_response_curve;
      C.line(p.querySelector("#hist-curve"), { series: [{ name: "expected CAR[0,+1]", x: cv.x, y: cv.mean, color: C.color(1) }], band: { x: cv.x, lo: cv.lo, hi: cv.hi },
        xfmt: v => pct(v, 1), yfmt: v => pct(v, 1), height: 240, zero: true, xlabel: "EPS surprise / price" });
      const lab = { eps_pos: "EPS beat", eps_neg: "EPS miss", rev_pos: "revenue beat", rev_neg: "revenue miss", gm: "gross-margin surprise", nq_sal: "next-qtr revenue guide", nq_eps: "next-qtr EPS guide",
                    fy_eps: "full-year EPS guide", car_pre: "pre-announcement run-up", disp: "dispersion", rev3m: "3-month revision" };
      const rows = rx.coefficients_train.filter(r => lab[r.feature]).map(r => ({ label: lab[r.feature], value: r.std_effect, color: r.std_effect >= 0 ? "var(--s1)" : "var(--s8)",
        note: `coef ${r.mean.toFixed(4)} [${r.lo.toFixed(4)}, ${r.hi.toFixed(4)}]` }));
      C.hbars(p.querySelector("#hist-coef"), { rows, fmt: v => pct(v, 2), labelWidth: 160 });
    }
    if (R.guidance && p.querySelector("#hist-guide")) {
      const gy = R.guidance_shares_by_year || R.guidance.by_year || [];
      C.line(p.querySelector("#hist-guide"), { series: [
        { name: "raise", x: gy.map(r => r.year), y: gy.map(r => r.share_raise), color: C.color(1) },
        { name: "maintain", x: gy.map(r => r.year), y: gy.map(r => r.share_maintain), color: "var(--bec-muted-ink)" },
        { name: "lower", x: gy.map(r => r.year), y: gy.map(r => r.share_lower), color: C.color(8) }],
        xfmt: v => String(Math.round(v)), yfmt: v => pct(v, 0), height: 220 });
    }
    if (R.guidance_pricing && p.querySelector("#hist-pricing")) {
      const qt = ((R.guidance_pricing.descriptive || {}).quintiles || {}).test || [];
      const qe = ((R.guidance_pricing_early || {}).descriptive || {}).quintiles || [];
      C.vbars(p.querySelector("#hist-pricing"), { cats: qt.map(r => "Q" + r.quintile), series: [
        ...(qe.length ? [{ name: "2005-2014", values: qe.map(r => r.mean_car / 100), color: C.color(2) }] : []),
        { name: "2019-2025", values: qt.map(r => r.mean_car / 100), color: C.color(1) }], yfmt: v => pct(v, 2), height: 220 });
    }
    if (R.tone_sp500 && p.querySelector("#hist-tone-dec")) {
      const td = R.tone_sp500.test_deciles || [];
      const lim = 1.15 * Math.max(1e-4, ...td.flatMap(r => [r.mean_car, r.mean_residual]).filter(Number.isFinite).map(Math.abs));
      C.vbars(p.querySelector("#hist-tone-dec"), { cats: td.map(r => "D" + r.decile), series: [
        { name: "mean CAR[0,+1]", values: td.map(r => r.mean_car), color: C.color(2) },
        { name: "residual after the numbers", values: td.map(r => r.mean_residual), color: C.color(1) }],
        yfmt: v => pct(v, 2), height: 220, ymin: -lim, ymax: lim });
    }
    if (R.tone_sp500 && p.querySelector("#hist-tone-year")) {
      const ty = R.tone_sp500.by_year || [];
      C.line(p.querySelector("#hist-tone-year"), { series: [{ name: "mean net tone", x: ty.map(r => r.year), y: ty.map(r => r.mean_net_tone), color: C.color(1) }],
        xfmt: v => String(Math.round(v)), yfmt: v => num(v, 1), height: 200, zero: true });
    }
    if (dc) {
      const cum = dc.cumulative;
      const names = { F0: "F0 long all", F1: "F1 point", F2: "F2 probabilistic" };
      const keys = Object.keys(cum);
      const x0 = cum[keys[0]].dates.map((_, i) => i);
      C.line(p.querySelector("#hist-cum"), { series: keys.map((k, j) => ({ name: names[k], x: x0, y: cum[k].cum, color: C.color(j + 1) })),
        xfmt: v => (cum[keys[0]].dates[Math.round(v)] || "").slice(0, 4), yfmt: v => pct(v, 0), height: 240, zero: true });
      C.vbars(p.querySelector("#hist-dec"), { cats: dc.deciles.map(d => String(d.decile + 1)), series: [
        { name: "expected", values: dc.deciles.map(d => d.mean_expected), color: C.color(1) },
        { name: "realised", values: dc.deciles.map(d => d.mean_realised), color: C.color(2) }], yfmt: v => pct(v, 2), height: 240 });
    }
  }

  // ------------------------------------------------------------------------------------------ calibration
  function calibration(p) {
    const beat = R.beat || {};
    const tl = { eps_beat: "EPS beat", rev_beat: "Revenue beat", gm_miss: "Gross-margin miss", ebitda_beat: "EBITDA beat" };
    const ml = { B0: "B0 coin flip", B1: "B1 pooled rate", B2: "B2 company only", B3: "B3 hierarchical", B4: "B4 features + HMC", B5: "B5 logistic (sklearn)" };
    const d = beat[state.calTarget];
    if (!d) { p.innerHTML = card("Calibration", "", "<p>No results.</p>"); return; }
    const per = d.periods[state.calPeriod] || d.periods.test;
    const models = Object.keys(per);
    p.innerHTML = `
      <div class="bec-row"><label>Target <select id="cal-t">${Object.keys(beat).map(k => `<option value="${k}" ${k === state.calTarget ? "selected" : ""}>${tl[k]}</option>`).join("")}</select></label>
        <label>Period <select id="cal-p">${Object.keys(d.periods).map(k => `<option value="${k}" ${k === state.calPeriod ? "selected" : ""}>${k}</option>`).join("")}</select></label>
        ${models.filter(m => m !== "B0").map(m => `<label><input type="checkbox" data-cm="${m}" ${state.calModels[m] ? "checked" : ""}> ${m}</label>`).join("")}</div>
      <div class="bec-grid bec-grid--even">
        <section class="bec-card"><div class="bec-card__head"><h3>Reliability diagram</h3><span class="bec-note">${per.B1 ? per.B1.n.toLocaleString() : ""} events; ten equal-count bins; bars = 95% Wilson intervals</span></div><div class="bec-plot" id="cal-rel"></div></section>
        <section class="bec-card"><div class="bec-card__head"><h3>Log loss by year</h3><span class="bec-note">lower is better; validation 2015-18, test 2019-25</span></div><div class="bec-plot" id="cal-year"></div></section>
      </div>
      ${card("Scores", `${tl[state.calTarget]}, ${state.calPeriod}; base rate ${pct(per.B0 ? per.B0.base_rate : NaN)}`, `<table class="bec-table"><thead><tr><th>Model</th><th>log loss</th><th>Brier</th><th>reliability</th><th>resolution</th><th>ECE</th><th>AUC</th><th>calibration slope</th><th>mean p</th></tr></thead><tbody>
        ${models.map(m => { const s = per[m]; return `<tr><td>${ml[m]}${d.selection[m] && d.selection[m].chosen && d.selection[m].chosen !== "hmc" ? ` <span class="bec-note">(${m === "B5" ? "C" : "half-life"} ${d.selection[m].chosen})</span>` : ""}</td><td class="num">${num(s.log_loss, 4)}</td><td class="num">${num(s.brier, 4)}</td><td class="num">${num(s.reliability, 4)}</td><td class="num">${num(s.resolution, 4)}</td><td class="num">${num(s.ece, 3)}</td><td class="num">${num(s.auc, 3)}</td><td class="num">${Number.isFinite(s.cal_slope) ? num(s.cal_slope, 2) + " [" + num(s.cal_slope_lo, 2) + ", " + num(s.cal_slope_hi, 2) + "]" : "-"}</td><td class="num">${pct(s.mean_p)}</td></tr>`; }).join("")}
        </tbody></table><p class="bec-note">Brier = reliability - resolution + uncertainty (Murphy). Calibration slope above 1 = forecasts too timid, below 1 = too extreme.</p>`)}
      ${R.priors_sensitivity ? card("Prior sensitivity (hierarchical beta-binomial, test years)", "how much the hyperprior matters", `<table class="bec-table"><thead><tr><th>Target</th><th>Hyperprior</th><th>log loss</th><th>ECE</th><th>difference vs empirical Bayes</th></tr></thead><tbody>
        ${Object.entries(R.priors_sensitivity).map(([t, v]) => Object.entries(v.priors).map(([k, s]) => `<tr><td>${tl[t]}</td><td>${{ eb: "empirical Bayes (default)", grid: "full Bayes, (a+b)^-5/2", conc100: "fixed concentration 100", conc2: "fixed concentration 2", eb_h1_exploratory: "EB, 1-year half-life (exploratory)", company_only_h1_reference: "company only, 1-year half-life (reference)" }[k] || k}</td><td class="num">${num(s.test_log_loss, 4)}</td><td class="num">${num(s.ece, 3)}</td><td class="num">${s.diff_vs_eb ? num(s.diff_vs_eb.estimate, 4) + " [" + num(s.diff_vs_eb.lo, 4) + ", " + num(s.diff_vs_eb.hi, 4) + "]" : "-"}</td></tr>`).join("")).join("")}
        </tbody></table>`) : ""}`;
    p.querySelector("#cal-t").addEventListener("change", e => { state.calTarget = e.target.value; calibration(panel()); });
    p.querySelector("#cal-p").addEventListener("change", e => { state.calPeriod = e.target.value; calibration(panel()); });
    p.querySelectorAll("input[data-cm]").forEach(cb => cb.addEventListener("change", () => { state.calModels[cb.dataset.cm] = cb.checked; calibration(panel()); }));
    const order = ["B1", "B2", "B3", "B4", "B5"], cols = { B1: C.color(4), B2: C.color(3), B3: C.color(2), B4: C.color(1), B5: C.color(7) };
    C.reliability(p.querySelector("#cal-rel"), { series: order.filter(m => state.calModels[m] && per[m] && per[m].reliability_table).map(m => ({ name: ml[m], rows: per[m].reliability_table, color: cols[m] })) });
    const by = d.by_year;
    C.line(p.querySelector("#cal-year"), { series: order.filter(m => state.calModels[m]).map(m => ({ name: ml[m], x: by.map(r => r.year), y: by.map(r => r[m]), color: cols[m] })),
      xfmt: v => String(Math.round(v)), yfmt: v => v.toFixed(3), height: 300 });
  }

  // ------------------------------------------------------------------------------------------ experiments
  function experiments(p) {
    const base = root.dataset.base || "./";
    const ex = R.experiments || [];
    const diag = (R.beat || {}).eps_beat ? R.beat.eps_beat.b4_diagnostics || [] : [];
    const posthoc = ((R.samplers || {}).beat_logistic || {}).hmc_centred_posthoc;
    p.innerHTML = `
      ${card("Experiment register", "every output file carries timestamp, model version, git commit, data provenance and an experiment id", `
        <table class="bec-table"><thead><tr><th>Experiment</th><th>Schema</th><th>Kind</th><th>Data</th><th>Generated</th><th>Download</th></tr></thead><tbody>
        ${ex.map(e => `<tr><td>${h(e.experiment_id || "")}</td><td>${h(e.schema)}</td><td>${h(e.result_kind || "")}</td><td>${h((e.data_provenance || []).join(", "))}</td><td>${h((e.generated_at || "").slice(0, 16))}</td>
          <td><a href="${base}downloads/${h(e.file.replace(/^results\//, ""))}" download>JSON</a>${e.file.endsWith(".json") && /beat|surprise|decision|reaction/.test(e.file) ? "" : ""}</td></tr>`).join("")}
        </tbody></table>
        <p class="bec-note">CSV tables: <a href="${base}downloads/beat/eps_beat_metrics.csv" download>beat metrics</a> &middot; <a href="${base}downloads/surprise/rev_metrics.csv" download>surprise metrics</a> &middot;
          <a href="${base}downloads/reaction/coefficients.csv" download>reaction coefficients</a> &middot; <a href="${base}downloads/decision/strategies.csv" download>strategies</a> &middot;
          <a href="${base}downloads/guidance/guidance_metrics.csv" download>guidance-revision metrics</a> &middot;
          <a href="${base}downloads/pricing/pricing_regressions.csv" download>guidance pricing 2015-2025</a> &middot;
          <a href="${base}downloads/pricing/pricing_early_regressions.csv" download>guidance pricing 2005-2014 and pooled</a> &middot;
          template histories: ${Object.keys(T).map(t => `<a href="${base}downloads/templates/history/${t}_history.csv" download>${t}</a>`).join(" ")}</p>`)}
      <div class="bec-grid bec-grid--even">
        ${card("Sampler diagnostics of model B4 (EPS beats)", "R-hat and bulk ESS of the slopes, mu and log tau, two chains x 400 draws", `<table class="bec-table"><thead><tr><th>Fit year</th><th>max R-hat</th><th>min ESS</th><th>divergences</th><th>tau</th></tr></thead><tbody>
          ${diag.map(r => `<tr><td>${r.year}</td><td class="num ${r.rhat_max > 1.01 ? "bec-warn" : ""}">${num(r.rhat_max, 3)}</td><td class="num">${num(r.ess_bulk_min, 0)}</td><td class="num">${r.divergent}</td><td class="num">${num(r.tau_mean, 3)}</td></tr>`).join("")}
          </tbody></table><p class="bec-note">With the pre-registered short runs (2 chains x 400 draws) the population mean and spread of the sector
          intercepts had not converged (R-hat up to 1.2); predictions were unaffected (they equal the plain logistic regression B5 to four decimals).
          Rerun with 4 chains x 1,000 draws on the 2004-14 window: max R-hat ${num(((R.samplers || {}).beat_logistic || {}).hmc ? R.samplers.beat_logistic.hmc.max_rhat : NaN, 3)}.
          ${posthoc ? `Post-hoc centred version: max R-hat ${num(posthoc.max_rhat, 3)}, sector intercepts within ${num(posthoc.max_abs_diff_sector_intercepts_vs_noncentred, 3)} of the non-centred fit.` : ""}
          So the warning was about run length, not about the model.</p>`)}
        ${card("Reproduce", "", `<pre class="bec-pre">python scripts/pull_wrds.py        # needs your WRDS login
python scripts/build_panel.py
python scripts/run_research.py all
python scripts/build_priors.py
python scripts/build_templates.py   # SEC data only
python scripts/export_web.py
pytest</pre><p class="bec-note">Without WRDS: the templates, the maths engine, the tests and this terminal all run on public or synthetic data.</p>`)}
      </div>`;
  }

  // ------------------------------------------------------------------------------------------------ maths
  function maths(p) {
    const sec = (title, tex, text) => `<section class="bec-card"><div class="bec-card__head"><h3>${title}</h3></div><div class="bec-tex" data-tex="${h(tex)}"></div><p>${text}</p></section>`;
    p.innerHTML = `<div class="bec-grid bec-grid--even">
      ${sec("Bayes' rule", "p(\\theta \\mid x) = \\frac{p(x \\mid \\theta)\\, p(\\theta)}{\\int p(x \\mid \\theta) p(\\theta)\\, d\\theta}", "Posterior = likelihood x prior, normalised by the evidence. Everything in the project is an application of this line.")}
      ${sec("Beta-binomial beat rates", "\\begin{gathered} p \\sim \\mathrm{Beta}(\\alpha,\\beta),\\quad k \\mid p \\sim \\mathrm{Bin}(n,p) \\\\ p \\mid k \\sim \\mathrm{Beta}(\\alpha+k,\\,\\beta+n-k),\\quad P(\\text{beat}) = \\frac{\\alpha+k}{\\alpha+\\beta+n} \\end{gathered}", "The prior acts like alpha + beta earlier quarters. With a population prior this is partial pooling (model B3).")}
      ${sec("Normal-normal: guidance as a measurement", "\\frac{1}{s_n^2} = \\frac{1}{s_0^2} + \\frac{1}{\\sigma^2},\\qquad m_n = s_n^2\\Big(\\frac{m_0}{s_0^2} + \\frac{z}{\\sigma^2}\\Big)", "Precisions add; the posterior mean weights each source by its precision.")}
      ${sec("Driver regressions (Normal-Inverse-Gamma)", "\\begin{gathered} V_n = (V_0^{-1} + X^\\top X)^{-1},\\quad m_n = V_n(V_0^{-1}m_0 + X^\\top y) \\\\ y_* \\sim t_{2a_n}\\big(x_*^\\top m_n,\\; \\tfrac{b_n}{a_n}(1 + x_*^\\top V_n x_*)\\big) \\end{gathered}", "Closed-form posterior and Student-t predictive. Ridge regression is the posterior mean; parameter uncertainty widens the forecast.")}
      ${sec("Hierarchical shrinkage", "\\theta_j \\mid y \\approx \\frac{y_j/s_j^2 + \\mu/\\tau^2}{1/s_j^2 + 1/\\tau^2},\\qquad B_j = \\frac{s_j^2}{s_j^2+\\tau^2}", "Noisy groups (large s_j) are pulled harder toward the population mean; tau, the spread between groups, is learned from the data.")}
      ${sec("Metropolis-Hastings", "\\alpha(x, x') = \\min\\Big(1, \\frac{\\pi(x')\\,q(x\\mid x')}{\\pi(x)\\,q(x'\\mid x)}\\Big)", "Detailed balance makes pi the stationary distribution; the normalising constant cancels.")}
      ${sec("Gibbs sampling", "\\theta_k^{(t+1)} \\sim p\\big(\\theta_k \\mid \\theta_{-k}^{(t)}, y\\big)", "A Metropolis-Hastings move whose proposal is the full conditional, so every move is accepted.")}
      ${sec("Hamiltonian Monte Carlo", "\\begin{gathered} H(\\theta,p) = -\\log\\pi(\\theta) + \\tfrac12 p^\\top M^{-1}p \\\\ p \\leftarrow p + \\tfrac{\\varepsilon}{2}\\nabla\\log\\pi,\\quad \\theta \\leftarrow \\theta + \\varepsilon M^{-1}p,\\quad p \\leftarrow p + \\tfrac{\\varepsilon}{2}\\nabla\\log\\pi \\end{gathered}", "Leapfrog is volume-preserving and reversible, so the acceptance probability is min(1, exp(H0 - H1)).")}
      ${sec("Scoring rules", "\\begin{gathered} \\mathrm{LL} = -[y\\log p + (1-y)\\log(1-p)],\\quad \\mathrm{BS} = \\mathrm{REL} - \\mathrm{RES} + \\mathrm{UNC} \\\\ \\mathrm{CRPS}(F,y) = E|X-y| - \\tfrac12 E|X-X'| \\end{gathered}", "Proper scoring rules reward honest probabilities; CRPS scores a whole predictive distribution in the units of the outcome.")}
      ${sec("Monte Carlo error", "\\hat p = \\frac1n\\sum_i \\mathbf 1\\{Y_i > c\\},\\qquad \\mathrm{se}(\\hat p) = \\sqrt{\\hat p(1-\\hat p)/n}", "10,000 scenarios give probabilities to about +-1 percentage point (95%).")}
      </div>
      <p class="bec-note">Full derivations, assumptions and numerical-stability notes: <a href="https://github.com/RasmusCodes/bayesian-earnings-casino/tree/main/docs/tutorial">the tutorial on GitHub</a>.</p>`;
    renderTex(p);
  }
  function renderTex(p) {
    const go = () => p.querySelectorAll(".bec-tex").forEach(el => { try { window.katex.render(el.dataset.tex, el, { displayMode: true, throwOnError: false }); } catch (e) { el.textContent = el.dataset.tex; } });
    if (window.katex) { go(); return; }
    p.querySelectorAll(".bec-tex").forEach(el => { el.textContent = el.dataset.tex; });
    if (!document.querySelector("link[data-bec-katex]")) {
      const l = document.createElement("link"); l.rel = "stylesheet"; l.href = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css"; l.dataset.becKatex = "1"; document.head.appendChild(l);
      const s = document.createElement("script"); s.src = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"; s.onload = go; document.head.appendChild(s);
    }
  }

  // ------------------------------------------------------------------------------------------------ boot
  function mount(el) {
    root = el;
    if (!tickers.length) { el.innerHTML = "<p>Template data did not load.</p>"; return; }
    resetCompany();
    simulate();
    shell();
    render();
  }
  window.BECApp = { mount };
  const host = document.getElementById("bec-terminal");
  if (host) mount(host);
})();

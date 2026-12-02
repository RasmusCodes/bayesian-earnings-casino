// Shared parity checks: run by parity.html in the browser and by tests/js/parity.mjs under Node.
// eslint-disable-next-line no-unused-vars
function runParity(B, cases, templates) {
  const results = [];
  const close = (a, b, tol) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));
  function deepClose(got, exp, tol) {
    if (Array.isArray(exp)) return exp.every((e, i) => deepClose(got[i], e, tol));
    if (exp && typeof exp === "object") return Object.keys(exp).every(k => deepClose(got[k], exp[k], tol));
    return close(got, exp, tol);
  }
  for (const c of cases.deterministic) {
    let got;
    if (c.fn === "incomeStatement") {
      const d = {};
      Object.entries(c.args[0]).forEach(([k, v]) => { d[k] = Float64Array.from(v); });
      const o = B.incomeStatement(d);
      got = {};
      Object.keys(c.expect).forEach(k => { got[k] = Array.from(o[k]); });
    } else {
      got = B[c.fn](...c.args);
    }
    results.push({ name: `${c.fn}(${JSON.stringify(c.args).slice(0, 40)})`, ok: deepClose(got, c.expect, c.tol), got, expect: c.expect });
  }
  for (const m of cases.monte_carlo) {
    const comp = templates[m.ticker];
    const sim = B.simulateCompany(comp, { n: m.n, seed: 4242 });
    const out = B.incomeStatement(sim, comp.eps_adjustment || 0);
    const rev = B.summarize(out.revenue), eps = B.summarize(out.eps_gaap);
    results.push({ name: `${m.ticker} median revenue`, ok: close(rev.q50, m.median_revenue, 0.01), got: rev.q50, expect: m.median_revenue });
    const epsTol = Math.max(0.05 * m.iqr_eps, 0.005);
    results.push({ name: `${m.ticker} median EPS`, ok: Math.abs(eps.q50 - m.median_eps) <= epsTol, got: eps.q50, expect: m.median_eps });
    for (const e of m.p_above) {
      const p = B.probAbove(out[e.measure], e.value);
      const se = Math.sqrt(2 * e.p * (1 - e.p) / m.n);
      results.push({ name: `${m.ticker} P(${e.measure} > ${e.value.toPrecision(4)})`, ok: Math.abs(p - e.p) <= 4 * se + 0.01, got: p, expect: e.p });
    }
  }
  return results;
}
if (typeof module !== "undefined") module.exports = { runParity };

// Bayesian Earnings Casino - browser engine.
// A JavaScript port of the parts of the Python package that the terminal runs live:
//   * random numbers (xoshiro128** + Box-Muller normals + Marsaglia-Tsang gammas, Student-t),
//   * linear algebra for small matrices (Cholesky, Jacobi eigen-decomposition, nearest correlation matrix),
//   * Normal-Inverse-Gamma posterior draws and the driver simulation of bec.forecast.drivers.DriverSet.simulate,
//   * the accounting identities of bec.forecast.accounting, sensitivity and the scenario-linked DCF,
//   * conjugate updates (beta-binomial, normal-normal) and three samplers on 2-D targets for the MCMC lab.
// Parity with Python is checked by web/test/parity.html (deterministic functions exactly, Monte Carlo summaries
// within their standard errors). Plain ES2017, no dependencies; exposed as window.BEC.
// @ts-check
(function (root) {
  "use strict";

  // ------------------------------------------------------------------------------------------------ random
  function splitmix32(a) {
    return function () {
      a |= 0; a = (a + 0x9e3779b9) | 0;
      let t = a ^ (a >>> 16); t = Math.imul(t, 0x21f0aaad);
      t = t ^ (t >>> 15); t = Math.imul(t, 0x735a2d97);
      return ((t = t ^ (t >>> 15)) >>> 0);
    };
  }

  /** xoshiro128** seeded by splitmix32; returns an object with uniform/normal/gamma/t/beta draws. */
  function makeRng(seed) {
    const sm = splitmix32(seed >>> 0);
    let s0 = sm(), s1 = sm(), s2 = sm(), s3 = sm();
    function next() {
      const result = Math.imul(rotl(Math.imul(s1, 5), 7), 9) >>> 0;
      const t = s1 << 9;
      s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3; s2 ^= t; s3 = rotl(s3, 11);
      return result;
    }
    function rotl(x, k) { return (x << k) | (x >>> (32 - k)); }
    let spare = null;
    const rng = {
      uniform() { return (next() + 0.5) / 4294967296; },
      normal() {
        if (spare !== null) { const v = spare; spare = null; return v; }
        const u1 = rng.uniform(), u2 = rng.uniform();
        const r = Math.sqrt(-2 * Math.log(u1));
        spare = r * Math.sin(2 * Math.PI * u2);
        return r * Math.cos(2 * Math.PI * u2);
      },
      gamma(shape) {                       // Marsaglia & Tsang (2000); shape < 1 via the u^(1/a) boost
        if (shape < 1) return rng.gamma(shape + 1) * Math.pow(rng.uniform(), 1 / shape);
        const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
        for (;;) {
          let x, v;
          do { x = rng.normal(); v = 1 + c * x; } while (v <= 0);
          v = v * v * v;
          const u = rng.uniform();
          if (u < 1 - 0.0331 * x * x * x * x) return d * v;
          if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
        }
      },
      t(df) { return rng.normal() / Math.sqrt(rng.gamma(df / 2) * 2 / df); },
      beta(a, b) { const x = rng.gamma(a), y = rng.gamma(b); return x / (x + y); },
    };
    return rng;
  }

  // ------------------------------------------------------------------------------------------- special fns
  const LANCZOS = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  function lgamma(x) {
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
    x -= 1;
    let a = LANCZOS[0];
    const t = x + 7.5;
    for (let i = 1; i < 9; i++) a += LANCZOS[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  function betaln(a, b) { return lgamma(a) + lgamma(b) - lgamma(a + b); }
  function betaPdf(x, a, b) {
    if (x <= 0 || x >= 1) return 0;
    return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - betaln(a, b));
  }
  function normPdf(x, m, s) { const z = (x - m) / s; return Math.exp(-0.5 * z * z) / (s * Math.sqrt(2 * Math.PI)); }
  function erf(x) {                       // Abramowitz-Stegun 7.1.26 refined by one Newton step on erfc tails
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  function normCdf(z) { return 0.5 * (1 + erf(z / Math.SQRT2)); }
  function tPdf(x, df, loc, scale) {
    const z = (x - loc) / scale;
    return Math.exp(lgamma((df + 1) / 2) - lgamma(df / 2) - 0.5 * Math.log(df * Math.PI) - ((df + 1) / 2) * Math.log1p(z * z / df)) / scale;
  }

  // ------------------------------------------------------------------------------------------ linear algebra
  function cholesky(A) {
    const n = A.length, L = A.map(() => new Array(n).fill(0));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let s = A[i][j];
        for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
        if (i === j) {
          if (s <= 0) throw new Error("not positive definite");
          L[i][i] = Math.sqrt(s);
        } else L[i][j] = s / L[j][j];
      }
    }
    return L;
  }
  function choleskyJitter(A) {
    let eps = 0;
    for (let k = 0; k < 10; k++) {
      try { return cholesky(A.map((r, i) => r.map((v, j) => v + (i === j ? eps : 0)))); }
      catch (e) { eps = eps === 0 ? 1e-12 : eps * 10; }
    }
    throw new Error("matrix not PSD");
  }
  /** Jacobi eigen-decomposition of a small symmetric matrix: returns {values, vectors (columns)}. */
  function eigSym(A) {
    const n = A.length;
    const a = A.map(r => r.slice());
    const v = a.map((r, i) => r.map((_, j) => (i === j ? 1 : 0)));
    for (let sweep = 0; sweep < 100; sweep++) {
      let off = 0;
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += a[i][j] * a[i][j];
      if (off < 1e-22) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq;
        }
      }
    }
    return { values: a.map((r, i) => r[i]), vectors: v };
  }
  /** Higham (2002) nearest correlation matrix with Dykstra's correction (same algorithm as the Python). */
  function nearestCorrelation(A, iters = 200) {
    const n = A.length;
    let Y = A.map(r => r.slice());
    let dS = A.map(r => r.map(() => 0));
    for (let it = 0; it < iters; it++) {
      const R = Y.map((r, i) => r.map((v, j) => v - dS[i][j]));
      const { values, vectors } = eigSym(R);
      const X = R.map((_, i) => R.map((__, j) => {
        let s = 0;
        for (let k = 0; k < n; k++) s += vectors[i][k] * Math.max(values[k], 0) * vectors[j][k];
        return s;
      }));
      dS = X.map((r, i) => r.map((v, j) => v - R[i][j]));
      const Yn = X.map((r, i) => r.map((v, j) => (i === j ? 1 : v)));
      let diff = 0, norm = 0;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { diff += (Yn[i][j] - Y[i][j]) ** 2; norm += Y[i][j] ** 2; }
      Y = Yn;
      if (Math.sqrt(diff / Math.max(norm, 1e-300)) < 1e-10) break;
    }
    return Y;
  }

  // ------------------------------------------------------------------------------------------- statistics
  function quantile(sorted, p) {
    if (!sorted.length) return NaN;
    const h = (sorted.length - 1) * p, lo = Math.floor(h), hi = Math.ceil(h);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (h - lo);
  }
  function sortedCopy(x) { return Float64Array.from(x).sort(); }
  function mean(x) { let s = 0; for (let i = 0; i < x.length; i++) s += x[i]; return s / x.length; }
  function variance(x) { const m = mean(x); let s = 0; for (let i = 0; i < x.length; i++) s += (x[i] - m) ** 2; return s / (x.length - 1); }
  function ranks(x) {
    const idx = Array.from(x, (_, i) => i).sort((a, b) => x[a] - x[b]);
    const r = new Float64Array(x.length);
    for (let i = 0; i < idx.length;) {
      let j = i;
      while (j + 1 < idx.length && x[idx[j + 1]] === x[idx[i]]) j++;
      const avg = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) r[idx[k]] = avg;
      i = j + 1;
    }
    return r;
  }
  function pearson(x, y) {
    const mx = mean(x), my = mean(y);
    let sxy = 0, sxx = 0, syy = 0;
    for (let i = 0; i < x.length; i++) { const a = x[i] - mx, b = y[i] - my; sxy += a * b; sxx += a * a; syy += b * b; }
    return sxy / Math.sqrt(sxx * syy);
  }
  function histogram(x, bins = 40, lo, hi) {
    const s = sortedCopy(x.filter(Number.isFinite));
    if (lo === undefined) lo = quantile(s, 0.005);
    if (hi === undefined) hi = quantile(s, 0.995);
    if (!(hi > lo)) { hi = lo + 1e-9; }
    const counts = new Array(bins).fill(0), w = (hi - lo) / bins;
    for (const v of s) { let b = Math.floor((Math.min(Math.max(v, lo), hi) - lo) / w); if (b >= bins) b = bins - 1; if (b < 0) b = 0; counts[b]++; }
    return { edges: Array.from({ length: bins + 1 }, (_, i) => lo + i * w), counts };
  }

  // ------------------------------------------------------------------------------- driver simulation (NIG)
  /**
   * Port of DriverSet.simulate (horizon 1). company = one entry of templates.json.
   * opts: {n, seed, shift: {driver: delta in modelled units}, sdMult: {driver: k}, corrScale (0 = independent,
   *        1 = estimated), paramUncertainty (true = draw (beta, sigma^2) per scenario)}
   */
  function simulateCompany(company, opts) {
    const n = opts.n || 10000, rng = makeRng(opts.seed || 1);
    const names = company.driver_order;
    const k = names.length;
    const s = opts.corrScale === undefined ? 1 : opts.corrScale;
    let R = company.corr.map((r, i) => r.map((v, j) => (i === j ? 1 : s * v)));
    let L;
    try { L = cholesky(R); } catch (e) { R = nearestCorrelation(R); L = choleskyJitter(R); }
    // per-driver posterior factors
    const post = names.map(nm => {
      const d = company.drivers[nm];
      return { d, LV: choleskyJitter(d.post.V), m: d.post.m, a: d.post.a, b: d.post.b,
               lags: d.last_values, regs: d.names };
    });
    const out = { revenue: new Float64Array(n), gross_margin: new Float64Array(n), opex: new Float64Array(n),
                  da: new Float64Array(n), nonop: new Float64Array(n), tax_rate: new Float64Array(n),
                  shares: new Float64Array(n), capex: new Float64Array(n), other_cash: new Float64Array(n), x: {}, z: {} };
    names.forEach(nm => { out.x[nm] = new Float64Array(n); out.z[nm] = new Float64Array(n); });
    const base = company.bases;
    const last = company.last_quarter;
    const eps = new Float64Array(k), z = new Float64Array(k);
    const cur = {};
    const lastLag = (arr, lag, fallback) => (arr.length >= lag ? arr[arr.length - lag] : fallback);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < k; j++) eps[j] = rng.normal();
      for (let r = 0; r < k; r++) { let acc = 0; for (let c = 0; c <= r; c++) acc += L[r][c] * eps[c]; z[r] = acc; }
      for (let j = 0; j < k; j++) {
        const nm = names[j], p = post[j], d = p.d;
        let beta = p.m, sigma;
        if (opts.paramUncertainty === false) {
          sigma = Math.sqrt(p.b / Math.max(p.a - 1, 1e-9));
        } else {
          const s2 = p.b / rng.gamma(p.a);
          sigma = Math.sqrt(s2);
          const e = p.m.map(() => rng.normal());
          beta = p.m.map((mv, r) => { let acc = 0; for (let c = 0; c <= r; c++) acc += p.LV[r][c] * e[c]; return mv + Math.sqrt(s2) * acc; });
        }
        const meanLag = p.lags.length ? mean(p.lags) : 0;
        let val = 0;
        p.regs.forEach((reg, r) => {
          let xv;
          if (reg === "const") xv = 1;
          else if (reg.startsWith("lag")) { const lag = parseInt(reg.slice(3), 10); const lv = lastLag(p.lags, lag, NaN); xv = Number.isFinite(lv) ? lv : meanLag; }
          else xv = cur[reg.split(":")[1]];
          val += xv * beta[r];
        });
        const sd = (opts.sdMult && opts.sdMult[nm]) || 1;
        val += sigma * z[j] * sd + ((opts.shift && opts.shift[nm]) || 0);
        val = Math.min(Math.max(val, d.bounds[0] === null ? -Infinity : d.bounds[0]), d.bounds[1] === null ? Infinity : d.bounds[1]);
        cur[nm] = val;
        out.x[nm][i] = val; out.z[nm][i] = z[j];
      }
      const rev = "rev_growth" in cur ? base.revenue[0] * Math.exp(cur.rev_growth) : last.revenue;
      out.revenue[i] = rev;
      out.gross_margin[i] = "gross_margin" in cur ? cur.gross_margin : last.gross_margin;
      out.opex[i] = ("opex_growth" in cur && base.opex) ? base.opex[0] * Math.exp(cur.opex_growth) : last.opex;
      out.da[i] = "da_ratio" in cur ? cur.da_ratio * rev : 0;
      out.nonop[i] = "nonop_ratio" in cur ? cur.nonop_ratio * rev : 0;
      out.capex[i] = "capex_ratio" in cur ? cur.capex_ratio * rev : 0;
      out.other_cash[i] = "other_cash_ratio" in cur ? cur.other_cash_ratio * rev : 0;
      out.tax_rate[i] = "tax_rate" in cur ? cur.tax_rate : 0.21;
      out.shares[i] = ("share_growth" in cur && base.shares) ? base.shares[0] * Math.exp(cur.share_growth) : company.last_shares;
    }
    return out;
  }

  /** Accounting identities (bec.forecast.accounting.income_statement), vectorised over draws. */
  function incomeStatement(d, epsAdjustment = 0) {
    const n = d.revenue.length;
    const o = { revenue: d.revenue, gross_margin: d.gross_margin, opex: d.opex, gross_profit: new Float64Array(n),
                ebit: new Float64Array(n), ebitda: new Float64Array(n), operating_margin: new Float64Array(n),
                pretax: new Float64Array(n), net_income: new Float64Array(n), eps_gaap: new Float64Array(n),
                eps: new Float64Array(n), fcf: new Float64Array(n) };
    for (let i = 0; i < n; i++) {
      const gp = d.revenue[i] * d.gross_margin[i];
      const ebit = gp - d.opex[i];
      const pretax = ebit + d.nonop[i];
      const rate = Math.min(Math.max(d.tax_rate[i], -0.5), 0.9);
      const ni = pretax - rate * Math.max(pretax, 0);
      o.gross_profit[i] = gp; o.ebit[i] = ebit; o.ebitda[i] = ebit + d.da[i];
      o.operating_margin[i] = d.revenue[i] !== 0 ? ebit / d.revenue[i] : NaN;
      o.pretax[i] = pretax; o.net_income[i] = ni;
      o.eps_gaap[i] = ni / d.shares[i]; o.eps[i] = o.eps_gaap[i] + epsAdjustment;
      o.fcf[i] = ni + d.da[i] + d.other_cash[i] - d.capex[i];
    }
    return o;
  }

  function summarize(x, qs = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]) {
    const s = sortedCopy(Array.from(x).filter(Number.isFinite));
    const out = { mean: mean(s) };
    qs.forEach(q => { out["q" + String(Math.round(q * 100)).padStart(2, "0")] = quantile(s, q); });
    return out;
  }

  function probAbove(x, v) { let c = 0, n = 0; for (const a of x) { if (Number.isFinite(a)) { n++; if (a > v) c++; } } return c / n; }

  /** Sensitivity: correlation ratio eta^2 (binned), Spearman rank correlation and the decile tornado swing. */
  function sensitivity(sim, y, names, bins = 20) {
    const rows = [];
    const ok = Array.from(y, v => Number.isFinite(v));
    const yy = Float64Array.from(y.filter((_, i) => ok[i]));
    const vy = variance(yy);
    names.forEach(nm => {
      const x = Float64Array.from(sim.x[nm].filter((_, i) => ok[i]));
      const r = ranks(x), n = x.length;
      const sums = new Array(bins).fill(0), cnt = new Array(bins).fill(0);
      let lo = 0, nlo = 0, hi = 0, nhi = 0;
      for (let i = 0; i < n; i++) {
        const q = r[i] / n;
        const b = Math.min(Math.floor(q * bins), bins - 1);
        sums[b] += yy[i]; cnt[b]++;
        if (q <= 0.1) { lo += yy[i]; nlo++; }
        if (q >= 0.9) { hi += yy[i]; nhi++; }
      }
      const bm = sums.map((s, b) => s / Math.max(cnt[b], 1));
      const my = mean(yy);
      let between = 0;
      for (let b = 0; b < bins; b++) between += cnt[b] * (bm[b] - my) ** 2;
      rows.push({ driver: nm, eta2: between / (n - 1) / vy, spearman: pearson(r, ranks(yy)),
                  low: lo / nlo, high: hi / nhi, swing: hi / nhi - lo / nlo });
    });
    rows.sort((a, b) => Math.abs(b.swing) - Math.abs(a.swing));
    return rows;
  }

  /** Scenario-linked DCF (port of bec.forecast.scenario.valuation). */
  function valuation(sim, outcomes, company, dials, seed = 7) {
    const rng = makeRng(seed);
    const n = outcomes.revenue.length;
    const hist = company.history.filter(r => r.revenue !== null);
    const ttm = hist.slice(-4).reduce((a, r) => a + r.revenue, 0);
    const vals = new Float64Array(n);
    const r = dials.discount_rate, gT = dials.terminal_growth, t = dials.tax_rate, years = 5;
    let tvShare = 0;
    for (let i = 0; i < n; i++) {
      const g1 = Math.min(Math.max(Math.exp(sim.x.rev_growth ? sim.x.rev_growth[i] : 0) - 1, -0.5), 1.5);
      const m1 = Math.min(Math.max(outcomes.operating_margin[i], -0.5), 0.8);
      const mLR = dials.long_run_margin + dials.long_run_margin_sd * rng.normal();
      const roic = Math.max(dials.roic + dials.roic_sd * rng.normal(), 0.03);
      let rev = ttm, pv = 0;
      for (let yr = 1; yr <= years; yr++) {
        const w = (yr - 1) / (years - 1);
        const g = (1 - w) * g1 + w * gT;
        rev *= 1 + g;
        const margin = (1 - yr / years) * m1 + (yr / years) * mLR;
        const nopat = rev * margin * (1 - t);
        pv += nopat * (1 - Math.max(g, 0) / roic) / Math.pow(1 + r, yr);
      }
      const tv = rev * (1 + gT) * mLR * (1 - t) * (1 - gT / roic) / (r - gT) / Math.pow(1 + r, years);
      const ev = pv + tv;
      tvShare += tv / ev;
      vals[i] = (ev - dials.net_debt) / dials.shares;
    }
    return { values: vals, terminalShare: tvShare / n };
  }

  // ------------------------------------------------------------------------------------- conjugate updates
  function betaBinomialUpdate(a, b, k, nTrials) { return { a: a + k, b: b + nTrials - k }; }
  // Dirichlet-multinomial (guidance lower / maintain / raise): posterior Dir(alpha + c); next outcome k with
  // probability (alpha_k + c_k) / (A + n); evidence of one ordered sequence (no multinomial coefficient)
  function dirichletPredictive(alpha, counts) {
    const post = alpha.map((a, k) => a + counts[k]);
    const s = post.reduce((x, y) => x + y, 0);
    return post.map(v => v / s);
  }
  function dirichletLogMarginal(counts, alpha) {
    const A = alpha.reduce((x, y) => x + y, 0), n = counts.reduce((x, y) => x + y, 0);
    let v = lgamma(A) - lgamma(A + n);
    for (let k = 0; k < alpha.length; k++) v += lgamma(alpha[k] + counts[k]) - lgamma(alpha[k]);
    return v;
  }
  function normalUpdate(m0, s0, z, noiseSd) {
    const prec = 1 / (s0 * s0) + 1 / (noiseSd * noiseSd);
    const v = 1 / prec;
    return { mean: v * (m0 / (s0 * s0) + z / (noiseSd * noiseSd)), sd: Math.sqrt(v) };
  }

  // ------------------------------------------------------------------------------------------ MCMC lab (2-D)
  const TARGETS = {
    gaussian: {
      label: "Correlated Gaussian (rho = 0.95)",
      logp(x, y) { const r = 0.95; return -(x * x - 2 * r * x * y + y * y) / (2 * (1 - r * r)); },
      grad(x, y) { const r = 0.95, c = 1 / (1 - r * r); return [-(x - r * y) * c, -(y - r * x) * c]; },
      range: [-3.5, 3.5, -3.5, 3.5], start: [-2.5, 2.5],
      gibbs(x, y, which, rng) { const r = 0.95, s = Math.sqrt(1 - r * r); return which === 0 ? [r * y + s * rng.normal(), y] : [x, r * x + s * rng.normal()]; },
    },
    banana: {
      label: "Banana (curved ridge)",
      logp(x, y) { const b = 0.5; const u = y - b * x * x + 2; return -0.5 * x * x / 4 - 0.5 * u * u; },
      grad(x, y) { const b = 0.5; const u = y - b * x * x + 2; return [-x / 4 + u * 2 * b * x, -u]; },
      range: [-5, 5, -4.5, 8], start: [-3.5, 4.5], gibbs: null,
    },
    funnel: {
      label: "Neal's funnel (hierarchical scale)",
      logp(v, x) { return -0.5 * v * v / 9 - 0.5 * v - 0.5 * x * x * Math.exp(-v); },
      grad(v, x) { return [-v / 9 - 0.5 + 0.5 * x * x * Math.exp(-v), -x * Math.exp(-v)]; },
      range: [-7, 7, -12, 12], start: [3, 6],
      gibbs(v, x, which, rng) {
        if (which === 1) return [v, Math.exp(v / 2) * rng.normal()];
        // v | x is not standard: one slice-free Metropolis step keeps the demo honest (labelled in the UI)
        const prop = v + 0.8 * rng.normal();
        const lp = TARGETS.funnel.logp, a = lp(prop, x) - lp(v, x);
        return [Math.log(rng.uniform()) < a ? prop : v, x];
      },
    },
  };

  /** One random-walk Metropolis step; returns {x, y, accepted, proposal}. */
  function mhStep(T, x, y, step, rng) {
    const px = x + step * rng.normal(), py = y + step * rng.normal();
    const a = T.logp(px, py) - T.logp(x, y);
    const acc = Math.log(rng.uniform()) < a;
    return { x: acc ? px : x, y: acc ? py : y, accepted: acc, proposal: [px, py] };
  }
  /** One HMC transition with identity mass; records the leapfrog path for drawing. */
  function hmcStep(T, x, y, eps, L, rng) {
    let q = [x, y];
    let p = [rng.normal(), rng.normal()];
    const H0 = -T.logp(q[0], q[1]) + 0.5 * (p[0] * p[0] + p[1] * p[1]);
    let g = T.grad(q[0], q[1]);
    const path = [q.slice()];
    p = [p[0] + 0.5 * eps * g[0], p[1] + 0.5 * eps * g[1]];
    for (let s = 0; s < L; s++) {
      q = [q[0] + eps * p[0], q[1] + eps * p[1]];
      path.push(q.slice());
      g = T.grad(q[0], q[1]);
      if (s < L - 1) p = [p[0] + eps * g[0], p[1] + eps * g[1]];
    }
    p = [p[0] + 0.5 * eps * g[0], p[1] + 0.5 * eps * g[1]];
    const H1 = -T.logp(q[0], q[1]) + 0.5 * (p[0] * p[0] + p[1] * p[1]);
    const dH = H1 - H0;
    const divergent = !Number.isFinite(dH) || dH > 1000;
    const acc = !divergent && Math.log(rng.uniform()) < -dH;
    return { x: acc ? q[0] : x, y: acc ? q[1] : y, accepted: acc, path, dH, divergent };
  }

  /** Effective sample size of one chain (Geyer initial positive sequence) - for the lab's live readout. */
  function essOneChain(x) {
    const n = x.length;
    if (n < 20) return NaN;
    const m = mean(x);
    let c0 = 0;
    for (let i = 0; i < n; i++) c0 += (x[i] - m) ** 2;
    c0 /= n;
    if (c0 <= 0) return n;
    let tau = 1;
    for (let t = 1; t < n - 1; t += 2) {
      let a = 0, b = 0;
      for (let i = 0; i < n - t; i++) a += (x[i] - m) * (x[i + t] - m);
      for (let i = 0; i < n - t - 1; i++) b += (x[i] - m) * (x[i + t + 1] - m);
      const pair = (a + b) / n / c0;
      if (pair <= 0) break;
      tau += 2 * pair;
    }
    return n / Math.max(tau, 1 / Math.log10(n));
  }

  root.BEC = { makeRng, lgamma, betaln, betaPdf, normPdf, normCdf, tPdf, cholesky, choleskyJitter, eigSym,
               nearestCorrelation, quantile, sortedCopy, mean, variance, ranks, pearson, histogram, simulateCompany,
               incomeStatement, summarize, probAbove, sensitivity, valuation, betaBinomialUpdate, normalUpdate,
               dirichletPredictive, dirichletLogMarginal, TARGETS, mhStep, hmcStep, essOneChain };
})(typeof window !== "undefined" ? window : globalThis);

// Node runner for the engine parity checks (used in CI): node tests/js/parity.mjs
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import vm from "node:vm";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const ctx = { window: {}, globalThis: {}, Math, Float64Array, Array, Object, Number, JSON, Error, Infinity, NaN, isFinite };
ctx.globalThis = ctx.window;
vm.createContext(ctx);
vm.runInContext(readFileSync(path.join(root, "web", "engine.js"), "utf8"), ctx);
const B = ctx.window.BEC;
const require = createRequire(import.meta.url);
const { runParity } = require(path.join(root, "web", "test", "parity_check.js"));
const cases = JSON.parse(readFileSync(path.join(root, "web", "test", "parity_cases.json"), "utf8"));
const templates = JSON.parse(readFileSync(path.join(root, "web", "data", "templates.json"), "utf8")).payload.companies;
const res = runParity(B, cases, templates);
const bad = res.filter(r => !r.ok);
for (const r of bad) console.log("FAIL", r.name, "js", r.got, "python", r.expect);
console.log(`${res.length - bad.length} of ${res.length} parity checks pass`);
process.exit(bad.length ? 1 : 0);

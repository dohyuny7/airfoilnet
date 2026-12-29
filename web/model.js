// The airfoilnet networks and geometry in plain JavaScript. Mirrors airfoilnet/mf/models.py, mf/data.py and
// geometry/*.py; tests/web/model.test.mjs checks it against PyTorch. No DOM here: the page, the worker and Node share it.

const f16 = new Float32Array(65536); // every half-precision value
for (let h = 0; h < 65536; h++) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  f16[h] = s * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15));
}

/** meta: model.json; buf: ArrayBuffer of weights.bin. */
export function loadModel(meta, buf) {
  const raw = new Uint16Array(buf);
  let at = 0;
  const take = n => { const o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = f16[raw[at + i]]; at += n; return o; };
  const nets = {};
  for (const [name, d] of Object.entries(meta.nets)) {
    const { members, n_in, n_out, width, depth } = d.shape, sizes = [n_in, ...Array(depth).fill(width), n_out];
    const layers = [];
    for (let l = 0; l + 1 < sizes.length; l++) {
      const a = sizes[l], b = sizes[l + 1];
      layers.push({ a, b, w: take(members * a * b), bias: take(members * b) });
    }
    nets[name] = { ...d, members, layers };
  }
  if (at !== raw.length) throw new Error('weights.bin does not match model.json');
  return { ...meta, nets };
}

export function features(model, c, re, alpha) {
  const { bounds, logre, alpha: al } = model.inputs, x = new Float32Array(16);
  for (let k = 0; k < 14; k++) x[k] = (c[k] - (bounds[k][0] + bounds[k][1]) / 2) / ((bounds[k][1] - bounds[k][0]) / 2);
  x[14] = (Math.log10(re) - logre[0]) / logre[1];
  x[15] = (alpha - al[0]) / al[1];
  return x;
}

/** One member on n points: x (n, a) row-major -> (n, n_out). */
function forward(net, m, x, n) {
  net.layers.forEach(({ a, b, w, bias }, l) => {
    const y = new Float32Array(n * b), W = w.subarray(m * a * b, (m + 1) * a * b), B = bias.subarray(m * b, (m + 1) * b);
    const last = l === net.layers.length - 1;
    for (let i = 0; i < n; i++) {
      const row = y.subarray(i * b, (i + 1) * b);
      row.set(B);
      let k = 0;
      for (; k + 3 < a; k += 4) {
        const p = i * a + k, x0 = x[p], x1 = x[p + 1], x2 = x[p + 2], x3 = x[p + 3];
        const o0 = k * b, o1 = o0 + b, o2 = o1 + b, o3 = o2 + b;
        for (let j = 0; j < b; j++) row[j] += x0 * W[o0 + j] + x1 * W[o1 + j] + x2 * W[o2 + j] + x3 * W[o3 + j];
      }
      for (; k < a; k++) for (let j = 0; j < b; j++) row[j] += x[i * a + k] * W[k * b + j];
      if (!last) for (let j = 0; j < b; j++) row[j] /= 1 + Math.exp(-row[j]); // SiLU
    }
    x = y;
  });
  return x;
}

/** Ensemble mean and standard deviation of (Cl, ln Cd, Cm) at each alpha. std is null for the XFOIL surrogate. */
export function polar(model, name, c, re, alphas) {
  const net = model.nets[name], n = alphas.length, x = new Float32Array(n * 16);
  alphas.forEach((a, i) => x.set(features(model, c, re, a), i * 16));
  const sum = new Float64Array(n * 3), sq = new Float64Array(n * 3);
  for (let m = 0; m < net.members; m++) {
    const y = forward(net, m, x, n);
    for (let i = 0; i < n * 3; i++) {
      const v = y[i] * net.scale[i % 3] + net.shift[i % 3];
      sum[i] += v;
      sq[i] += v * v;
    }
  }
  const [mid, half] = model.inputs.alpha;
  return alphas.map((a, i) => {
    const mean = [0, 1, 2].map(j => sum[i * 3 + j] / net.members);
    const std = net.cal ? net.cal.map(({ p, s2 }, j) => { // Calibration._var
      const v = Math.max(sq[i * 3 + j] / net.members - mean[j] ** 2, 0), t = Math.min(Math.max((a - mid) / half, -1), 1);
      return Math.sqrt(Math.exp(p[0]) * v + s2 * Math.exp(Math.min(Math.max(p[1] + p[2] * t + p[3] * t * t, -12), 6)));
    }) : null;
    return { alpha: a, mean, std };
  });
}

// ---- geometry (CST, N1 = 0.5, N2 = 1, order 6, trailing edge 0.25 % chord) ----
const COMB = [1, 6, 15, 20, 15, 6, 1], TE = 0.0025;
export const basis = (x, k) => Math.sqrt(x) * (1 - x) * COMB[k] * x ** k * (1 - x) ** (6 - k);
/** c: 14 coefficients (upper 0-6, lower 0-6); side 0 = upper, 1 = lower. */
export function surface(c, side, x) {
  let z = (side ? -1 : 1) * x * TE / 2;
  for (let k = 0; k < 7; k++) z += c[side * 7 + k] * basis(x, k);
  return z;
}
export const cosine = n => Array.from({ length: n }, (_, i) => (1 - Math.cos(Math.PI * i / (n - 1))) / 2);

export function thickness(c) {
  let t = -1, at = 0;
  for (let i = 0; i <= 1000; i++) { const d = surface(c, 0, i / 1000) - surface(c, 1, i / 1000); if (d > t) { t = d; at = i / 1000; } }
  return { t, at };
}

function gradient(z, x) { // numpy.gradient on an uneven grid
  const n = z.length, g = new Array(n);
  g[0] = (z[1] - z[0]) / (x[1] - x[0]);
  g[n - 1] = (z[n - 1] - z[n - 2]) / (x[n - 1] - x[n - 2]);
  for (let i = 1; i < n - 1; i++) {
    const a = x[i] - x[i - 1], b = x[i + 1] - x[i];
    g[i] = (a * a * z[i + 1] + (b * b - a * a) * z[i] - b * b * z[i - 1]) / (a * b * (a + b));
  }
  return g;
}

/** Reasons the shape is outside the space the models were trained on (sampling.is_valid plus the coefficient bounds). */
export function outside(model, c) {
  const out = [], x = cosine(200), { t } = thickness(c), z = [0, 1].map(s => x.map(v => surface(c, s, v)));
  if (t < 0.08 || t > 0.18) out.push(`thickness is ${(t * 100).toFixed(1)}%, outside 8-18%`);
  if (x.some((_, i) => i > 0 && i < 199 && z[0][i] <= z[1][i])) out.push('the surfaces cross');
  const wavy = z.some(s => {
    const d = gradient(gradient(s, x), x).filter((v, i) => x[i] >= 0.05 && x[i] <= 0.95 && Math.abs(v) > model.curv_eps);
    return d.filter((v, i) => i && Math.sign(v) !== Math.sign(d[i - 1])).length > 2;
  });
  if (wavy) out.push('a surface has more bends than any training shape');
  const n = c.filter((v, k) => v < model.inputs.bounds[k][0] - 1e-9 || v > model.inputs.bounds[k][1] + 1e-9).length;
  if (n) out.push(`${n} of 14 shape coefficients ${n > 1 ? 'are' : 'is'} beyond the training range`);
  return out;
}

function solve(A, b) { // Gaussian elimination with pivoting
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let i = 0; i < n; i++) {
    const p = M.reduce((q, r, j) => j >= i && Math.abs(r[i]) > Math.abs(M[q][i]) ? j : q, i);
    [M[i], M[p]] = [M[p], M[i]];
    if (Math.abs(M[i][i]) < 1e-14) throw new Error('too few points on one surface');
    for (let j = i + 1; j < n; j++) { const f = M[j][i] / M[i][i]; for (let k = i; k <= n; k++) M[j][k] -= f * M[i][k]; }
  }
  for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) M[i][n] -= M[i][k] * M[k][n]; M[i][n] /= M[i][i]; }
  return M.map(r => r[n]);
}

/** Selig-order [x, z] points -> 14 coefficients; same normalization and least squares as geometry/named.py and cst.py. */
export function fitCst(pts) {
  const te = p => [(p[0][0] + p.at(-1)[0]) / 2, (p[0][1] + p.at(-1)[1]) / 2];
  let t = te(pts), le = pts.reduce((a, p) => Math.hypot(p[0] - t[0], p[1] - t[1]) > Math.hypot(a[0] - t[0], a[1] - t[1]) ? p : a);
  pts = pts.map(p => [p[0] - le[0], p[1] - le[1]]);
  t = te(pts);
  const L = Math.hypot(...t), co = t[0] / L, si = t[1] / L;
  pts = pts.map(([x, z]) => [(x * co + z * si) / L, (-x * si + z * co) / L]);
  const i = pts.reduce((q, p, j) => p[0] < pts[q][0] ? j : q, 0);
  let halves = [pts.slice(0, i + 1), pts.slice(i)];
  const mean = h => h.reduce((a, p) => a + p[1], 0) / h.length;
  if (mean(halves[0]) < mean(halves[1])) halves.reverse(); // listed lower surface first
  return halves.flatMap((h, s) => {
    const A = Array.from({ length: 7 }, () => Array(7).fill(0)), b = Array(7).fill(0);
    for (const [x0, z] of h) {
      const x = Math.min(Math.max(x0, 0), 1), B = COMB.map((_, k) => basis(x, k)), r = z - (s ? -1 : 1) * x * TE / 2;
      for (let p = 0; p < 7; p++) { b[p] += B[p] * r; for (let q = 0; q < 7; q++) A[p][q] += B[p] * B[q]; }
    }
    return solve(A, b);
  });
}

/** Text of a Selig or Lednicer .dat file -> Selig-order points. */
export function parseDat(text) {
  const blocks = [[]];
  let counts = null;
  for (const line of text.split(/\r?\n/)) {
    const v = line.trim().split(/[\s,]+/).map(Number);
    if (v.length !== 2 || v.some(n => !Number.isFinite(n)) || !line.trim()) { if (blocks.at(-1).length) blocks.push([]); continue; }
    if (v[0] > 1.5 && v[1] > 1.5) { counts = v; continue; } // Lednicer header: points per surface
    blocks.at(-1).push(v);
  }
  let p = blocks.flat();
  if (counts) p = [...p.slice(0, counts[0]).reverse(), ...p.slice(counts[0] + (Math.hypot(p[0][0] - p[counts[0]]?.[0], p[0][1] - p[counts[0]]?.[1]) < 1e-9 ? 1 : 0))];
  if (p.length < 20) throw new Error('needs at least 20 lines of "x y" coordinates');
  if (p.length > 5000) throw new Error('has more than 5,000 points');
  return p;
}

/** Four-digit NACA, open trailing edge (geometry/naca.py). */
export function naca4(code, n = 161) {
  const m = code[0] / 100, p = code[1] / 10, t = code.slice(2) / 100, up = [], lo = [];
  for (const x of cosine(n)) {
    const y = 5 * t * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1015 * x ** 4);
    const f = x < p, k = !m || !p ? 0 : f ? m / p ** 2 : m / (1 - p) ** 2;
    const yc = k * (f ? 2 * p * x - x * x : 1 - 2 * p + 2 * p * x - x * x), th = Math.atan(2 * k * (p - x));
    up.push([x - y * Math.sin(th), yc + y * Math.cos(th)]);
    lo.push([x + y * Math.sin(th), yc - y * Math.cos(th)]);
  }
  return [...up.reverse(), ...lo.slice(1)];
}

import { basis, cosine, fitCst, naca4, outside, parseDat, surface, thickness } from './model.js';

const $ = id => document.getElementById(id), NS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, ...kids) => { // SVG element
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids);
  return e;
};
const h = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const minus = s => String(s).replace('-', '−');
const fix = (v, d) => minus(Math.abs(v) < 0.5 * 10 ** -d ? (0).toFixed(d) : v.toFixed(d));
const Z = 1.96; // 95 % of a Gaussian

const FINE = Array.from({ length: 45 }, (_, i) => -4 + i / 2), COARSE = FINE.filter((_, i) => i % 2 === 0);
let model, foils = [], worker, ready = false, busy = false, queued = null, seq = 0, view = null, hoverAt = null;
const st = { c: null, start: null, name: '', foil: null, re: 3e6, alpha: 4 }, history = [];

// ---- numbers ----
const cd = r => Math.exp(r.mean[1]) * 1e4;
function at(rows, a) { // linear interpolation between grid angles
  const i = Math.min(Math.max(rows.findIndex(r => r.alpha >= a), 1), rows.length - 1), p = rows[i - 1], q = rows[i], t = (a - p.alpha) / (q.alpha - p.alpha);
  const mix = k => p[k] && p[k].map((v, j) => v + t * (q[k][j] - v));
  return { alpha: a, mean: mix('mean'), std: mix('std') };
}
const edited = () => st.c.some((v, k) => v !== st.start[k]);
const ransSet = () => (!st.foil || edited()) ? null : st.foil.rans.find(r => Math.abs(r.re / st.re - 1) < 1e-3)?.rows ?? null;

function request(coarse = false) {
  if (!ready) return;
  const jobs = [{ net: 'mf', c: st.c, re: st.re }, { net: 'xfoil', c: st.c, re: st.re }];
  if (edited() && !coarse) jobs.push({ net: 'mf', c: st.start, re: st.re });
  queued = { id: ++seq, alphas: coarse ? COARSE : FINE, jobs };
  pump();
}
function pump() { if (!busy && queued) { busy = true; worker.postMessage(queued); queued = null; } }

// ---- airfoil editor ----
const X = Array.from({ length: 7 }, (_, k) => (k + 0.5) / 7.5); // where each coefficient moves the surface most
const outline = (c, sx, sz) => {
  const x = cosine(90), p = [...x.toReversed().map(v => [v, surface(c, 0, v)]), ...x.slice(1).map(v => [v, surface(c, 1, v)])];
  return 'M' + p.map(([a, b]) => `${sx(a).toFixed(2)} ${sz(b).toFixed(2)}`).join('L') + 'Z';
};
let sc = null, foilPath, startPath, windG, windText;
const dots = [];
function buildShape() {
  const svg = $('shape');
  windG = el('g', { 'clip-path': 'url(#sky)', stroke: 'var(--wind)', 'stroke-width': 1.5 });
  windText = el('text', { x: 0 });
  startPath = el('path', { fill: 'none', stroke: 'var(--on)', 'stroke-width': 1.5, 'stroke-dasharray': '2 5' });
  foilPath = el('path', { fill: 'var(--on)' });
  svg.append(el('clipPath', { id: 'sky' }, el('rect', { id: 'skyrect' })), windG, foilPath, startPath, windText);
  for (let i = 0; i < 14; i++) {
    const g = el('g', { class: 'h', tabindex: 0, role: 'slider', 'aria-orientation': 'vertical',
      'aria-label': `${i < 7 ? 'Upper' : 'Lower'} surface at ${Math.round(X[i % 7] * 100)}% chord` },
    el('circle', { r: 21, fill: 'transparent' }), el('circle', { r: 7, class: 'dot' }));
    let from = null;
    g.addEventListener('pointerdown', e => {
      if (e.button) return;
      g.setPointerCapture(e.pointerId); g.classList.add('on'); push();
      from = { y: e.clientY, v: st.c[i] };
      e.preventDefault(); g.focus({ focusVisible: false });
    });
    g.addEventListener('pointermove', e => { if (from) set(i, from.v + (from.y - e.clientY) / sc.k / basis(X[i % 7], i % 7), true); });
    const end = () => { if (!from) return; if (st.c[i] === from.v) history.pop(); from = null; g.classList.remove('on'); drawShape(); request(); };
    g.addEventListener('pointerup', end); g.addEventListener('pointercancel', end);
    g.addEventListener('keydown', e => {
      const d = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 5, PageDown: -5 }[e.key];
      if (!d) return;
      e.preventDefault(); if (!e.repeat) push(); set(i, st.c[i] + d * 0.002 / basis(X[i % 7], i % 7), false);
    });
    dots.push(g); svg.append(g);
  }
}
const push = () => { history.push([...st.c]); if (history.length > 100) history.shift(); };
function set(i, v, coarse) { // keep the coefficient in the training range (or where the loaded airfoil already is)
  const [lo, hi] = model.inputs.bounds[i], s = st.start[i];
  st.c = st.c.with(i, Math.min(Math.max(v, Math.min(lo, s)), Math.max(hi, s)));
  drawShape(); request(coarse);
}
function drawShape() {
  const svg = $('shape'), w = svg.clientWidth, pad = w < 600 ? 12 : 40, k = (w - 2 * pad) / 1, H = Math.max(k * 0.34, 150);
  svg.setAttribute('viewBox', `0 0 ${w} ${H}`); svg.style.height = `${H}px`;
  const sx = x => pad + x * k, sz = z => H * 0.53 - z * k;
  for (const [a, v] of [['x', -w], ['y', 0], ['width', 3 * w], ['height', H - 26]]) $('skyrect').setAttribute(a, v);
  sc = { k };
  foilPath.setAttribute('d', outline(st.c, sx, sz));
  startPath.setAttribute('d', edited() ? outline(st.start, sx, sz) : '');
  const slope = Math.tan(st.alpha * Math.PI / 180), gap = 30;
  windG.replaceChildren(...Array.from({ length: Math.ceil((H + Math.abs(slope) * w) / gap) + 4 }, (_, i) => {
    const y = (i - 1) * gap + Math.min(slope, 0) * w;
    return el('line', { x1: -w, y1: y + slope * w, x2: 2 * w, y2: y - 2 * slope * w });
  }));
  windText.setAttribute('y', H - 8);
  windText.textContent = `Wind from the left at ${fix(st.alpha, 1)}°`;
  dots.forEach((g, i) => {
    const x = X[i % 7], z = surface(st.c, i < 7 ? 0 : 1, x);
    g.setAttribute('transform', `translate(${sx(x)} ${sz(z)})`);
    g.setAttribute('aria-valuenow', (z * 100).toFixed(1)); g.setAttribute('aria-valuetext', `${(z * 100).toFixed(1)}% chord`);
  });
  const t = thickness(st.c);
  let cam = 0; for (const x of cosine(200)) { const m = (surface(st.c, 0, x) + surface(st.c, 1, x)) / 2; if (Math.abs(m) > Math.abs(cam)) cam = m; }
  $('facts').textContent = `${st.name}${edited() ? ', edited' : ''}. ${(t.t * 100).toFixed(1)}% thick at ${Math.round(t.at * 100)}% chord, ${fix(cam * 100, 1)}% camber.`
    + (st.foil && !edited() ? ' Not used to train the model.' : '');
  const why = outside(model, st.c), warn = $('warn');
  warn.hidden = !why.length; warn.textContent = why.length ? `Outside the training range, so don't trust the numbers: ${why.join('; ')}.` : '';
  $('undo').disabled = !history.length; $('reset').disabled = !edited();
}
function load(name, c, foil = null) {
  Object.assign(st, { name, c: [...c], start: [...c], foil }); history.length = 0;
  if (foil) st.re = foil.rans.at(-1).re;
  controls(); drawShape(); request();
}

// ---- controls ----
function controls() {
  $('re').value = Math.log10(st.re); $('alpha').value = st.alpha;
  $('reout').textContent = `${(st.re / 1e6).toFixed(2)} million`; $('aout').textContent = `${fix(st.alpha, 1)}°`;
  const chips = $('chips'); chips.replaceChildren();
  if (st.foil) chips.append(h('span', { textContent: 'RANS points at' }), ...st.foil.rans.map(r => {
    const b = h('button', { textContent: `${(r.re / 1e6).toFixed(2)} million`, onclick: () => { st.re = r.re; controls(); request(); } });
    b.setAttribute('aria-pressed', Math.abs(r.re / st.re - 1) < 1e-3);
    return b;
  }));
}

// ---- readout, legend, charts ----
const LINE = { model: ['var(--model)', 2.5, ''], xf: ['var(--xf)', 2, '7 4'], base: ['var(--base)', 2, '2 4'] };
function render() {
  if (!view) return;
  const [mf, xf, base] = view.out, r = at(mf, st.alpha), [cl, , cm] = r.mean, D = cd(r), e = Math.exp(Z * r.std[1]);
  const tiles = [['Lift, Cl', fix(cl, 3), `${fix(cl - Z * r.std[0], 3)} to ${fix(cl + Z * r.std[0], 3)}`],
    ['Drag, Cd in counts', D.toFixed(D < 100 ? 1 : 0), `${(D / e).toFixed(0)} to ${(D * e).toFixed(0)}`],
    ['Moment, Cm at quarter chord', fix(cm, 4), `${fix(cm - Z * r.std[2], 4)} to ${fix(cm + Z * r.std[2], 4)}`],
    ['Lift to drag', fix(cl / D * 1e4, 0), `XFOIL-level model: ${fix(at(xf, st.alpha).mean[0] / cd(at(xf, st.alpha)) * 1e4, 0)}`]];
  $('read').replaceChildren(...tiles.map(([a, b, c], i) => h('div', {}, a, h('b', { textContent: b }), h('small', { textContent: i < 3 ? `95% band ${c}` : c }))));
  const rans = ransSet(), items = [['Model, with 95% band', 'model'], ['XFOIL-level model', 'xf']];
  if (base) items.push(['Model, before your edits', 'base']);
  $('legend').replaceChildren(...items.map(([t, k]) => {
    const s = el('svg', { width: 34, height: 16, 'aria-hidden': true });
    if (k === 'model') s.append(el('rect', { width: 34, height: 16, fill: 'var(--band)' }));
    s.append(el('line', { x1: 0, x2: 34, y1: 8, y2: 8, stroke: LINE[k][0], 'stroke-width': LINE[k][1], 'stroke-dasharray': LINE[k][2] }));
    return h('li', {}, s, t);
  }));
  if (rans) $('legend').append(h('li', {}, el('svg', { width: 14, height: 14, 'aria-hidden': true }, el('circle', { cx: 7, cy: 7, r: 4.5, fill: 'var(--rans)' })), 'RANS (SU2)'));
  CHARTS.forEach(c => chart(c, mf, xf, base, rans));
  if ($('table').closest('details').open) table();
}
const nice = (lo, hi, n) => { const s = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(s)), q = [1, 2, 2.5, 5, 10].find(m => m * p >= s) * p; return Array.from({ length: Math.floor(hi / q + 1e-9) - Math.ceil(lo / q - 1e-9) + 1 }, (_, i) => (Math.ceil(lo / q - 1e-9) + i) * q); };
const CHARTS = [
  { title: 'Lift coefficient against angle of attack', y: r => r.mean[0], band: r => [r.mean[0] - Z * r.std[0], r.mean[0] + Z * r.std[0]], rans: p => p[1], d: 2, name: 'Cl' },
  { title: 'Drag in counts against angle of attack (log scale)', log: true, y: cd, band: r => [cd(r) * Math.exp(-Z * r.std[1]), cd(r) * Math.exp(Z * r.std[1])], rans: p => p[2] * 1e4, d: 0, name: 'Cd' },
  { title: 'Moment coefficient against angle of attack', y: r => r.mean[2], band: r => [r.mean[2] - Z * r.std[2], r.mean[2] + Z * r.std[2]], rans: p => p[3], d: 3, name: 'Cm' },
  { title: 'Lift coefficient against drag in counts', polar: true, y: r => r.mean[0], rans: p => p[1], d: 2, name: 'Cl' }];
function chart(c, mf, xf, base, rans) {
  if (!c.svg) {
    c.svg = el('svg', { role: 'img', 'aria-label': c.title }); c.tip = h('div', { className: 'tip', hidden: true });
    $('charts').append(h('figure', {}, h('h3', { textContent: c.title }), c.svg, c.tip));
    const angle = e => {
      const b = c.svg.getBoundingClientRect(), px = e.clientX - b.left, py = e.clientY - b.top;
      if (!c.polar) return Math.min(Math.max(Math.round(c.inv(px) * 2) / 2, -4), 18);
      return view.out[0].reduce((q, r) => Math.hypot(c.sx(cd(r)) - px, c.sy(c.y(r)) - py) < Math.hypot(c.sx(cd(q)) - px, c.sy(c.y(q)) - py) ? r : q).alpha;
    };
    c.svg.addEventListener('pointermove', e => { hoverAt = angle(e); hover(); });
    c.svg.addEventListener('pointerleave', () => { hoverAt = null; hover(); });
    c.svg.addEventListener('click', e => { st.alpha = angle(e); controls(); drawShape(); render(); });
  }
  const W = c.svg.clientWidth, H = c.svg.clientHeight, L = 50, R = 10, T = 12, B = 42;
  const all = [...mf.map(c.y), ...xf.map(c.y), ...(base ?? []).map(c.y), ...(rans ?? []).map(c.rans), ...(c.band ? mf.flatMap(c.band) : [])];
  let lo = Math.min(...all), hi = Math.max(...all);
  if (!c.log) { const p = Math.max((hi - lo) * 0.05, 0.01); lo -= p; hi += p; } else { lo *= 0.9; hi *= 1.1; }
  // Post-stall drag would squash the useful part of the polar.
  const xhi = c.polar ? Math.min(Math.max(...mf.map(cd), ...(rans ?? []).map(p => p[2] * 1e4)) * 1.05, Math.min(...mf.map(cd)) * 5) : 18.4, xlo = c.polar ? 0 : -4.4;
  const f = c.log ? Math.log : v => v, sx = v => L + (v - xlo) / (xhi - xlo) * (W - L - R), sy = v => T + (f(hi) - f(v)) / (f(hi) - f(lo)) * (H - T - B);
  Object.assign(c, { sx, sy, inv: p => xlo + (p - L) / (W - L - R) * (xhi - xlo) });
  const yt = c.log ? [20, 50, 100, 200, 500, 1000, 2000, 5000].filter(v => v >= lo && v <= hi) : nice(lo, hi, 5), xt = c.polar ? nice(0, xhi, 5) : [-4, 0, 4, 8, 12, 16];
  const id = `clip${CHARTS.indexOf(c)}`, plot = el('g', { 'clip-path': `url(#${id})` }), dec = c.log ? 0 : Math.max(c.d - 1, 1);
  const px = c.polar ? cd : r => r.alpha, path = rows => 'M' + rows.map(r => `${sx(px(r)).toFixed(1)} ${sy(c.y(r)).toFixed(1)}`).join('L');
  if (c.band) plot.append(el('path', { fill: 'var(--band)', d: 'M' + [...mf.map(r => [r.alpha, c.band(r)[1]]), ...mf.toReversed().map(r => [r.alpha, c.band(r)[0]])].map(([a, v]) => `${sx(a).toFixed(1)} ${sy(v).toFixed(1)}`).join('L') + 'Z' }));
  for (const [rows, k] of [[base, 'base'], [xf, 'xf'], [mf, 'model']]) if (rows) plot.append(el('path', { d: path(rows), fill: 'none', stroke: LINE[k][0], 'stroke-width': LINE[k][1], 'stroke-dasharray': LINE[k][2], 'stroke-linejoin': 'round' }));
  for (const p of rans ?? []) plot.append(el('circle', { cx: sx(c.polar ? p[2] * 1e4 : p[0]), cy: sy(c.rans(p)), r: 4.5, fill: 'var(--rans)', stroke: 'var(--bg)', 'stroke-width': 1.5 }));
  const r = at(mf, st.alpha);
  if (!c.polar) plot.prepend(el('line', { x1: sx(st.alpha), x2: sx(st.alpha), y1: T, y2: H - B, stroke: 'var(--mut)' }));
  plot.append(el('circle', { cx: sx(px(r)), cy: sy(c.y(r)), r: 6, fill: 'var(--bg)', stroke: 'var(--model)', 'stroke-width': 3 }));
  c.hov = el('g'); plot.append(c.hov);
  c.svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  c.svg.replaceChildren(el('clipPath', { id }, el('rect', { x: L, y: T, width: W - L - R, height: H - T - B })),
    ...yt.map(v => el('g', {}, el('line', { x1: L, x2: W - R, y1: sy(v), y2: sy(v), stroke: 'var(--rule)' }), el('text', { x: L - 8, y: sy(v) + 4, 'text-anchor': 'end' }, c.log ? String(v) : fix(v, dec)))),
    ...xt.map(v => el('text', { x: sx(v), y: H - B + 18, 'text-anchor': 'middle' }, minus(v))), plot,
    el('text', { x: L + (W - L - R) / 2, y: H - 4, 'text-anchor': 'middle' }, c.polar ? 'Cd, counts' : 'Angle of attack, degrees'));
}
function hover() {
  if (!view) return;
  const rans = ransSet();
  for (const c of CHARTS) {
    c.hov.replaceChildren(); c.tip.hidden = hoverAt === null;
    if (hoverAt === null) continue;
    const r = at(view.out[0], hoverAt), x = at(view.out[1], hoverAt), p = rans?.find(q => Math.abs(q[0] - hoverAt) < 1e-6);
    const X0 = c.sx(c.polar ? cd(r) : hoverAt), Y0 = c.sy(c.y(r)), num = v => c.log ? v.toFixed(v < 100 ? 1 : 0) : fix(v, c.d + 1);
    if (!c.polar) c.hov.append(el('line', { x1: X0, x2: X0, y1: 0, y2: 999, stroke: 'var(--mut)', 'stroke-dasharray': '2 3' }));
    c.hov.append(el('circle', { cx: X0, cy: Y0, r: 5, fill: 'var(--model)' }));
    const rows = c.polar ? [`Cl ${fix(r.mean[0], 3)}, Cd ${cd(r).toFixed(1)}`] : [`Model ${num(c.y(r))}`, `XFOIL-level ${num(c.y(x))}`, ...(p ? [`RANS ${num(c.rans(p))}`] : [])];
    c.tip.replaceChildren(h('strong', { textContent: `${fix(hoverAt, 1)}°` }), ...rows.map(t => h('div', { textContent: t })));
    const W = c.svg.clientWidth, w = c.tip.offsetWidth, left = X0 + 14 + w > W ? X0 - 14 - w : X0 + 14;
    c.tip.style.left = `${Math.max(left, 0)}px`; c.tip.style.top = `40px`;
  }
}
const HEAD = ['Angle', 'Cl', '±', 'Cd, counts', 'low', 'high', 'Cm', '±', 'XFOIL-level Cl', 'Cd', 'Cm'];
const cells = () => view.out[0].map((r, i) => { const x = view.out[1][i], D = cd(r), e = Math.exp(Z * r.std[1]);
  return [r.alpha.toFixed(1), r.mean[0].toFixed(4), (Z * r.std[0]).toFixed(4), D.toFixed(1), (D / e).toFixed(1), (D * e).toFixed(1), r.mean[2].toFixed(4), (Z * r.std[2]).toFixed(4), x.mean[0].toFixed(4), cd(x).toFixed(1), x.mean[2].toFixed(4)]; });
function table() {
  $('table').replaceChildren(h('thead', {}, h('tr', {}, ...HEAD.map(t => h('th', { textContent: t })))),
    h('tbody', {}, ...cells().map(r => h('tr', {}, ...r.map(t => h('td', { textContent: minus(t) }))))));
}

// ---- accuracy bars (docs/figures/phase4/flat/errors.csv, random airfoils, pre_stall, 100 training airfoils) ----
const BARS = [['This model', 8.5], ['NeuralFoil', 18.3], ['XFOIL', 23.4], ['RANS data only', 29.3]];
$('bars').append(...BARS.map(([n, v]) => { const i = h('i', { textContent: v }); i.style.setProperty('--w', `${v / 29.3 * 82}%`); return h('div', {}, h('span', { textContent: n }), i); }));

// ---- events ----
$('re').addEventListener('input', e => { st.re = 10 ** e.target.value; controls(); request(true); });
$('re').addEventListener('change', () => request());
$('alpha').addEventListener('input', e => { st.alpha = +e.target.value; controls(); drawShape(); render(); });
$('foil').addEventListener('change', e => { const f = foils.find(q => q.id === +e.target.value); if (f) load(f.name, f.c, f); });
$('undo').addEventListener('click', () => { st.c = history.pop(); drawShape(); request(); });
$('reset').addEventListener('click', () => { push(); st.c = [...st.start]; drawShape(); request(); });
const custom = (name, c) => { load(name, c); const s = $('foil'); s.querySelector('[value=""]')?.remove(); s.prepend(h('option', { value: '', textContent: name })); s.value = ''; };
$('nacaform').addEventListener('submit', e => {
  e.preventDefault();
  const v = $('naca').value.trim(), ok = /^(00|[1-9][1-9])\d\d$/.test(v) && +v.slice(2) > 0;
  $('naca').setCustomValidity(ok ? '' : 'Enter four digits, such as 2412'); $('naca').reportValidity();
  if (ok) custom(`NACA ${v}`, fitCst(naca4(v)));
});
$('naca').addEventListener('input', () => $('naca').setCustomValidity(''));
$('file').addEventListener('change', async e => { const f = e.target.files[0]; if (f) { $('dat').value = (await f.slice(0, 5e5).text()); $('fit').click(); } e.target.value = ''; });
$('fit').addEventListener('click', () => {
  try {
    const t = $('dat').value, first = t.trim().split(/\r?\n/)[0]?.trim() ?? '', c = fitCst(parseDat(t));
    if (!c.every(Number.isFinite)) throw new Error('could not be fitted');
    $('daterr').textContent = ''; custom(/[a-z]/i.test(first) ? first.slice(0, 40) : 'Your airfoil', c); scrollTo({ top: 0 });
  } catch (err) { $('daterr').textContent = `Can't load this airfoil: the file ${err.message}.`; }
});
$('table').closest('details').addEventListener('toggle', () => view && table());
$('copy').addEventListener('click', async () => {
  const head = 'alpha_deg,cl,cl_95,cd_counts,cd_95_low,cd_95_high,cm,cm_95,xfoil_cl,xfoil_cd_counts,xfoil_cm';
  try { await navigator.clipboard.writeText([head, ...cells().map(r => r.join(','))].join('\n')); $('copied').textContent = 'Copied'; } catch { $('copied').textContent = "The browser didn't allow copying"; }
});
new ResizeObserver(() => { if (st.c) { drawShape(); render(); } }).observe($('charts'));

// ---- start ----
async function start(saved) {
  const get = async p => { const r = await fetch(p); if (!r.ok) throw new Error(`${p}: ${r.status}`); return r; };
  try {
    [model, foils] = await Promise.all(['data/model.json', 'data/airfoils.json'].map(p => get(p).then(r => r.json())));
    const group = (label, list) => { const g = h('optgroup', { label }); g.append(...list.map(f => h('option', { value: f.id, textContent: f.name }))); return g; };
    $('foil').append(group('Known airfoils', foils.filter(f => f.named)), group('Random test airfoils', foils.filter(f => !f.named)));
    buildShape();
    if (saved?.c) {
      const f = foils.find(q => q.id === saved.foil) ?? null;
      Object.assign(st, saved, { foil: f });
      if (f) $('foil').value = f.id; else { $('foil').prepend(h('option', { value: '', textContent: st.name })); $('foil').value = ''; }
      controls(); drawShape();
    } else { const f = foils.find(q => q.name === 'NACA 4412'); $('foil').value = f.id; load(f.name, f.c, f); }
    globalThis.claude?.hot?.snapshot(() => ({ ...st, foil: st.foil?.id ?? null }));

    const r = await get(`data/${model.weights}`), total = model.bytes, chunks = [];
    let got = 0;
    for (const rd = r.body.getReader(); ;) { const { done, value } = await rd.read(); if (done) break; chunks.push(value); got += value.length; $('load').textContent = `Loading the model, ${(got / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`; }
    let buf = await new Blob(chunks).arrayBuffer();
    if (model.weights.endsWith('.json')) { // for hosts that refuse .bin files: the same bytes in base64
      const s = JSON.parse(new TextDecoder().decode(buf)), u = new Uint8Array(s.reduce((n, t) => n + t.length * 0.75, 0));
      let at = 0;
      for (const t of s) { const b = atob(t); for (let i = 0; i < b.length; i++) u[at++] = b.charCodeAt(i); }
      buf = u.buffer.slice(0, at);
    }
    worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    worker.onerror = () => fail();
    worker.onmessage = ({ data: d }) => {
      if (d.ready) { ready = true; $('load').hidden = true; request(); return; }
      busy = false; view = d; render(); hover(); pump();
    };
    worker.postMessage({ meta: model, buf }, [buf]);
  } catch (err) { console.error(err); fail(); }
}
function fail() { $('load').hidden = false; $('load').textContent = "The model didn't load. Reload the page to try again."; }
const hot = globalThis.claude?.hot;
if (hot?.ready) hot.ready(start); else start(hot?.data);

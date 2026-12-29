// node --test tests/web/model.test.mjs   (Node 22+, no packages). Fixtures come from scripts/export_web.py.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { fitCst, loadModel, naca4, outside, parseDat, polar, surface, cosine, thickness } from '../../web/model.js';

const read = p => readFileSync(new URL(p, import.meta.url)), json = p => JSON.parse(read(p));
const bin = read('../../web/data/weights.bin');
const model = loadModel(json('../../web/data/model.json'), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length));
const foils = json('../../web/data/airfoils.json'), chk = json('check.json');
const byName = n => foils.find(f => f.name === n);

test('matches PyTorch on test-set inputs', () => {
  const w = { cl: 0, cd: 0, cm: 0, std: 0, xcl: 0, xcd: 0 }, up = (k, v) => { w[k] = Math.max(w[k], Math.abs(v)); };
  chk.c.forEach((c, i) => {
    const [r] = polar(model, 'mf', c, chk.re[i], [chk.alpha[i]]), [x] = polar(model, 'xfoil', c, chk.re[i], [chk.alpha[i]]);
    const m = chk.mean[i], f = chk.xfoil[i];
    up('cl', r.mean[0] - m[0]); up('cd', Math.exp(r.mean[1] - m[1]) - 1); up('cm', r.mean[2] - m[2]);
    r.std.forEach((s, j) => up('std', s / chk.std[i][j] - 1));
    up('xcl', x.mean[0] - f[0]); up('xcd', Math.exp(x.mean[1] - f[1]) - 1);
  });
  console.log('largest differences (Cd and std relative):', w);
  assert.ok(w.cl < 1e-3 && w.cd < 1e-3 && w.cm < 3e-4 && w.std < 0.01 && w.xcl < 1e-3 && w.xcd < 1e-3);
});

test('a batch equals single points', () => {
  const c = foils[0].c, a = [-4, 0, 7.5, 18], b = polar(model, 'mf', c, 3e6, a);
  a.forEach((v, i) => polar(model, 'mf', c, 3e6, [v])[0].mean.forEach((m, j) => assert.ok(Math.abs(m - b[i].mean[j]) < 1e-9)));
});

test('coordinates fit to the coefficients Python gives', () => {
  for (const [code, name] of [['0012', 'NACA 0012'], ['4412', 'NACA 4412']])
    fitCst(naca4(code)).forEach((v, k) => assert.ok(Math.abs(v - byName(name).c[k]) < 1e-5, `${name} c${k}`));
  for (const [file, name] of [['sd7037', 'SD7037'], ['s809', 'S809']])
    fitCst(parseDat(read(`../../data/airfoils/${file}.dat`).toString())).forEach(
      (v, k) => assert.ok(Math.abs(v - byName(name).c[k]) < 1e-5, `${name} c${k}`));
});

test('Lednicer files and lower-surface-first files give the same shape', () => {
  const c = byName('NACA 4412').c, x = cosine(60);
  const col = s => x.map(v => `${v.toFixed(7)} ${surface(c, s, v).toFixed(7)}`);
  const led = parseDat(`NACA 4412\n 60. 60.\n\n${col(0).join('\n')}\n\n${col(1).join('\n')}\n`);
  const near = p => { const f = fitCst(p); for (const v of cosine(40)) for (const s of [0, 1]) assert.ok(Math.abs(surface(f, s, v) - surface(c, s, v)) < 3e-4); };
  near(led);
  near([...led].reverse());
});

test('bad coordinate text is refused', () => {
  assert.throws(() => parseDat('hello\n1 2\n'), /at least 20/);
});

test('training-space check agrees with Python', () => {
  for (const f of foils) {
    const why = outside(model, f.c).filter(s => !s.includes('coefficient'));
    assert.equal(why.length === 0, f.valid, `${f.name}: ${why}`);
  }
  assert.ok(outside(model, byName('S809').c).some(s => s.includes('thickness')));
  assert.ok(Math.abs(thickness(byName('NACA 0012').c).t - 0.12) < 2e-3);
});

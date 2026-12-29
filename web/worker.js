// Runs the networks off the page's thread.
import { loadModel, polar } from './model.js';
let model;
onmessage = ({ data: d }) => {
  if (d.meta) { model = loadModel(d.meta, d.buf); postMessage({ ready: true }); return; }
  postMessage({ id: d.id, alphas: d.alphas, out: d.jobs.map(j => polar(model, j.net, j.c, j.re, d.alphas)) });
};

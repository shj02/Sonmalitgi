// JS 인식(docs/js/sign.js)이 파이썬과 같은 답을 내는지 확인
// 실행: node test/compare.mjs   (먼저 venv\Scripts\python export_web.py 로 test/cases.json 만들기)
import { readFileSync } from 'node:fs';
import { fromWeb, toSequence, predict, topK, qualityWarnings } from '../docs/js/sign.js';

const root = new URL('../', import.meta.url);
const meta = JSON.parse(readFileSync(new URL('docs/model/sign_model.json', root), 'utf-8'));
const buf = readFileSync(new URL('docs/model/sign_model.bin', root));
const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4), w = {};
let at = 0;
for (const { name, shape } of meta.weights) {
  const n = shape.reduce((a, b) => a * b, 1);
  w[name] = all.subarray(at, at + n);
  at += n;
}
const model = { meta, w };
const { cases, web_cases } = JSON.parse(readFileSync(new URL('test/cases.json', root), 'utf-8'));

let worst = 0, sameTop = 0, sameStage = 0, sameWarn = 0;
for (const c of cases) {
  const t0 = performance.now();
  const probs = predict(toSequence(c.raw, meta), model);
  const ms = performance.now() - t0;
  for (const [i, p] of c.probs_top) worst = Math.max(worst, Math.abs(probs[i] - p));
  const all3 = topK(probs, meta, 5).map(r => r[0]), stage = topK(probs, meta, 5, meta.stages[c.stage].words);
  sameTop += all3[0] === c.all_top[0][0];
  sameStage += stage[0][0] === c.stage_top[0][0];
  sameWarn += JSON.stringify(qualityWarnings(c.raw, stage[0][1])) === JSON.stringify(c.warnings);
  if (c === cases[0]) console.log(`한 번 인식 시간 ${ms.toFixed(1)}ms`);
}
let webWorst = 0;
for (const wc of web_cases) {
  fromWeb(wc.frame, meta).forEach((p, i) => p.forEach((v, k) => { webWorst = Math.max(webWorst, Math.abs(v - wc.pts[i][k])); }));
}
console.log(`녹화 ${cases.length}개 | 확률 최대 차이 ${worst.toExponential(2)} | 전체 1등 같음 ${sameTop}/${cases.length}` +
            ` | 단계 1등 같음 ${sameStage}/${cases.length} | 경고 같음 ${sameWarn}/${cases.length}`);
console.log(`웹 좌표 변환 최대 차이 ${webWorst.toExponential(2)}`);

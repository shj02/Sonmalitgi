// 대화 후보 단어 설계 비교: 손 구간(단어 하나)을 인식할 때 공통 단어를 얼마나 약하게 볼지
// 실행: node test/candidates.mjs
import { readFileSync } from 'node:fs';
import { splitByHands, toSequence, predict, SENTENCE } from '../docs/js/sign.js';

const root = new URL('../', import.meta.url);
const meta = JSON.parse(readFileSync(new URL('docs/model/sign_model.json', root), 'utf-8'));
const buf = readFileSync(new URL('docs/model/sign_model.bin', root));
const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4), w = {};
let at = 0;
for (const { name, shape } of meta.weights) { const n = shape.reduce((a, b) => a * b, 1); w[name] = all.subarray(at, at + n); at += n; }
const model = { meta, w };
const cases = JSON.parse(readFileSync(new URL('test/sentence_cases.json', root), 'utf-8')).filter(c => c.gap === 8);
const COMMON = ['안녕하세요', '감사합니다', '미안합니다', '괜찮다', '그렇다', '아니다', '맞다', '좋다', '싫다', '알다', '모르다',
                '무엇', '왜', '어디', '누구', '얼마', '있다', '없다', '주다', '원하다', '필요', '다시', '지금', '부탁', '도와주다', '기다리다'];
const EXTRA = { 4: ['차다', '뜨겁다', '시원하다', '우유', '하나', '여기'] };
const idx = new Map(meta.labels.map((l, i) => [l, i]));

// 손 구간마다 확률을 한 번만 계산해 둠
const items = [];
for (const c of cases) {
  const parts = splitByHands(c.raw, { ...SENTENCE, pad: 0 });
  if (parts.length !== 2) continue;
  parts.forEach(([s, e], i) => items.push({ stage: c.stage, answer: c.words[i], probs: predict(toSequence(c.raw.slice(s, e), meta), model) }));
}
for (const weight of [1, 0.5, 0.3, 0.15, 0.05]) {
  let top1 = 0, top3 = 0, top5 = 0;
  for (const it of items) {
    const main = new Set([...meta.stages[it.stage].words, ...(EXTRA[it.stage] || [])]);
    const cands = [...new Set([...main, ...COMMON])];
    const ranked = cands.map(wd => [wd, it.probs[idx.get(wd)] * (main.has(wd) ? 1 : weight)]).sort((a, b) => b[1] - a[1]).map(x => x[0]);
    const r = ranked.indexOf(it.answer);
    top1 += r === 0; top3 += r >= 0 && r < 3; top5 += r >= 0 && r < 5;
  }
  const p = v => `${Math.round(v / items.length * 100)}%`;
  console.log(`공통 단어 가중치 ${weight}: 1등 ${p(top1)} | 3등 안 ${p(top3)} | 5등 안 ${p(top5)}  (${items.length}개)`);
}

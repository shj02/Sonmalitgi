// 문장 인식 시험: 가짜 문장(두 단어)을 제대로 두 단어로 나누고 맞히는지
// 실행: node test/sentence.mjs   (먼저 venv\Scripts\python test\make_sentence_cases.py)
import { readFileSync } from 'node:fs';
import { recognizeSentence, topK, SENTENCE } from '../docs/js/sign.js';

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
const cases = JSON.parse(readFileSync(new URL('test/sentence_cases.json', root), 'utf-8'));

// 화면(index.html)의 대화 단어 목록과 같게
const COMMON = ['안녕하세요', '감사합니다', '미안합니다', '괜찮다', '그렇다', '아니다', '맞다', '좋다', '싫다', '알다', '모르다',
                '무엇', '왜', '어디', '누구', '얼마', '있다', '없다', '주다', '원하다', '필요', '다시', '지금',
                '부탁', '도와주다', '기다리다'];
const EXTRA = { 4: ['차다', '뜨겁다', '시원하다', '우유', '하나', '여기'] };

const opt = { ...SENTENCE };
for (const arg of process.argv.slice(2)) { const [k, v] = arg.split('='); opt[k] = Number(v); }

const stat = { 0: [0, 0, 0, 0], 8: [0, 0, 0, 0] };        // gap별 [문장 맞음, 단어 수 맞음, 전체, 두 단어 모두 후보 5개 안]
let ms = 0, slowest = 0;
for (const c of cases) {
  const cands = [...new Set([...meta.stages[c.stage].words, ...(EXTRA[c.stage] || []), ...COMMON])];
  const t0 = performance.now();
  const weights = new Map(COMMON.filter(wd => !meta.stages[c.stage].words.includes(wd) && !(EXTRA[c.stage] || []).includes(wd))
                                .map(wd => [wd, opt.commonWeight ?? 0.15]));
  const found = recognizeSentence(c.raw, model, cands, opt, weights).map(x => topK(x.probs, meta, 5, cands, weights).map(r => r[0]));
  const words = found.map(top => top[0]);
  const t = performance.now() - t0;
  ms += t; slowest = Math.max(slowest, t);
  const s = stat[c.gap];
  s[0] += words.join() === c.words.join();
  s[1] += words.length === 2;
  s[2] += 1;
  s[3] += found.length === 2 && found.every((top, i) => top.includes(c.words[i]));
}
const pct = (a, b) => `${a}/${b} (${Math.round(a / b * 100)}%)`;
console.log('설정', JSON.stringify(opt));
console.log(`바로 이어서: 문장 정답 ${pct(stat[0][0], stat[0][2])} | 두 단어로 나눔 ${pct(stat[0][1], stat[0][2])} | 둘 다 후보 5개 안 ${pct(stat[0][3], stat[0][2])}`);
console.log(`손 내림 끼움: 문장 정답 ${pct(stat[8][0], stat[8][2])} | 두 단어로 나눔 ${pct(stat[8][1], stat[8][2])} | 둘 다 후보 5개 안 ${pct(stat[8][3], stat[8][2])}`);
console.log(`문장 하나 인식 시간: 평균 ${(ms / cases.length / 1000).toFixed(2)}초, 가장 느림 ${(slowest / 1000).toFixed(2)}초`);

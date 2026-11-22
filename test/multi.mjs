// 단어 수별 문장 인식 시험: 2·3·4단어 가짜 문장을 몇 개나 제대로 나누고 맞히는지
// 실행: node test/multi.mjs   (먼저 venv\Scripts\python test\make_multi_cases.py)
import { readFileSync } from 'node:fs';
import { recognizeSentence, topK, SENTENCE } from '../docs/js/sign.js';

const root = new URL('../', import.meta.url);
const meta = JSON.parse(readFileSync(new URL('docs/model/sign_model.json', root), 'utf-8'));
const buf = readFileSync(new URL('docs/model/sign_model.bin', root));
const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4), w = {};
let at = 0;
for (const { name, shape } of meta.weights) { const n = shape.reduce((a, b) => a * b, 1); w[name] = all.subarray(at, at + n); at += n; }
const model = { meta, w };
const cases = JSON.parse(readFileSync(new URL('test/multi_cases.json', root), 'utf-8'));

// 화면(index.html)의 대화 단어 목록·가중치와 같게
const COMMON = ['안녕하세요', '감사합니다', '미안합니다', '괜찮다', '그렇다', '아니다', '맞다', '좋다', '싫다', '알다', '모르다',
                '무엇', '왜', '어디', '누구', '얼마', '있다', '없다', '주다', '원하다', '필요', '다시', '지금', '부탁', '도와주다', '기다리다'];
const EXTRA = { 1: ['일', '이', '삼', '사', '오', '육', '칠', '팔', '구', '십', '이십', '삼십', '사십', '오십'],
                4: ['차다', '뜨겁다', '시원하다', '우유', '하나', '여기'] };

const stat = {};                                           // `${단어 수}-${gap}` → 결과 모음
for (const c of cases) {
  const main = [...meta.stages[c.stage].words, ...(EXTRA[c.stage] || [])];
  const cands = [...new Set([...main, ...COMMON])];
  const weights = new Map(COMMON.filter(x => !main.includes(x)).map(x => [x, 0.15]));
  const t0 = performance.now();
  const found = recognizeSentence(c.raw, model, cands, SENTENCE, weights).map(x => topK(x.probs, meta, 5, cands, weights).map(r => r[0]));
  const ms = performance.now() - t0;
  const key = `${c.words.length}-${c.gap}`;
  const s = stat[key] ??= { n: 0, count: 0, exact: 0, top5: 0, wordsRight: 0, words: 0, ms: 0, slow: 0 };
  s.n++; s.ms += ms; s.slow = Math.max(s.slow, ms);
  s.count += found.length === c.words.length;
  s.exact += found.length === c.words.length && found.every((t, i) => t[0] === c.words[i]);
  s.top5 += found.length === c.words.length && found.every((t, i) => t.includes(c.words[i]));
  // 단어 개수가 달라도, 순서대로 맞힌 단어 수 (가장 긴 공통 부분열)
  const a = c.words, b = found.map(t => t[0]);
  const L = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++)
    L[i][j] = a[i - 1] === b[j - 1] ? L[i - 1][j - 1] + 1 : Math.max(L[i - 1][j], L[i][j - 1]);
  s.wordsRight += L[a.length][b.length]; s.words += a.length;
}
const pct = (a, b) => `${Math.round(a / b * 100)}%`;
for (const n of [2, 3, 4]) for (const gap of [8, 0]) {
  const s = stat[`${n}-${gap}`];
  if (!s) continue;
  console.log(`${n}단어 ${gap ? '손 내림' : '바로 이어서'}: 단어 수 맞게 나눔 ${pct(s.count, s.n)} | 전부 1등 ${pct(s.exact, s.n)}` +
              ` | 전부 후보 5개 안 ${pct(s.top5, s.n)} | 맞힌 단어 비율 ${pct(s.wordsRight, s.words)} | 평균 ${(s.ms / s.n / 1000).toFixed(1)}초, 최대 ${(s.slow / 1000).toFixed(1)}초`);
}

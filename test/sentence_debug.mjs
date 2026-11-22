// 문장 인식이 어디서 틀리는지 보기: 단어 하나 기준 정확도, 손 구간 나누기, 몇 개 예시
import { readFileSync } from 'node:fs';
import { recognizeSentence, splitByHands, toSequence, predict, topK, SENTENCE } from '../docs/js/sign.js';

const root = new URL('../', import.meta.url);
const meta = JSON.parse(readFileSync(new URL('docs/model/sign_model.json', root), 'utf-8'));
const buf = readFileSync(new URL('docs/model/sign_model.bin', root));
const all = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4), w = {};
let at = 0;
for (const { name, shape } of meta.weights) { const n = shape.reduce((a, b) => a * b, 1); w[name] = all.subarray(at, at + n); at += n; }
const model = { meta, w };
const cases = JSON.parse(readFileSync(new URL('test/sentence_cases.json', root), 'utf-8'));
const COMMON = ['안녕하세요', '감사합니다', '미안합니다', '괜찮다', '그렇다', '아니다', '맞다', '좋다', '싫다', '알다', '모르다',
                '무엇', '왜', '어디', '누구', '얼마', '있다', '없다', '주다', '원하다', '필요', '다시', '지금', '부탁', '도와주다', '기다리다'];
const EXTRA = { 4: ['차다', '뜨겁다', '시원하다', '우유', '하나', '여기'] };

const opt = { ...SENTENCE };
for (const arg of process.argv.slice(2)) { const [k, v] = arg.split('='); opt[k] = Number(v); }
const stageOnly = opt.common === 0;                          // common=0 이면 공통 단어 없이 단계 단어만
let single = 0, singleN = 0, partsOk = 0, gapN = 0;
const shown = [];
for (const c of cases.filter(c => c.gap === 8)) {
  const cands = stageOnly ? meta.stages[c.stage].words
    : [...new Set([...meta.stages[c.stage].words, ...(EXTRA[c.stage] || []), ...COMMON])];
  const parts = splitByHands(c.raw, opt);
  gapN++;
  partsOk += parts.length === 2;
  // 손 구간을 그대로 단어 하나로 인식하면 맞는지 (나누기 문제인지, 인식 문제인지 가르기)
  if (parts.length === 2) {
    parts.forEach(([s, e], i) => {
      const top = topK(predict(toSequence(c.raw.slice(s, e), meta), model), meta, 1, cands)[0][0];
      single += top === c.words[i]; singleN++;
    });
  }
  if (shown.length < 6) {
    const got = recognizeSentence(c.raw, model, cands).map(x => `${topK(x.probs, meta, 1, cands)[0][0]}[${x.start}-${x.end}]`);
    shown.push(`${c.words.join('+')} (${c.raw.length}프레임) 손구간 ${JSON.stringify(parts)} → ${got.join(' ')}`);
  }
}
console.log(`손 내림 끼운 문장: 손 구간이 정확히 2개로 나뉨 ${partsOk}/${gapN}`);
console.log(`나뉜 손 구간을 단어 하나로 인식했을 때 정답 ${single}/${singleN}`);
shown.forEach(s => console.log(' ', s));

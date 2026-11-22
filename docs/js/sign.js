// 손말잇기 수어 인식 (브라우저용). 파이썬 keypoints.py + LSTM 모델과 똑같이 계산함
// 한 프레임 = 관절 50개 × [x, y, 신뢰도] (픽셀 좌표)
//   0~7: 코, 목, 오른어깨, 오른팔꿈치, 오른손목, 왼어깨, 왼팔꿈치, 왼손목 / 8~28: 왼손 / 29~49: 오른손

export async function loadModel(base) {
  const [meta, buf] = await Promise.all([
    fetch(`${base}/sign_model.json`, { cache: 'no-cache' }).then(r => r.json()),   // 고친 단어 이름이 바로 보이게 매번 새로 확인
    fetch(`${base}/sign_model.bin`, { cache: 'no-cache' }).then(r => r.arrayBuffer()),
  ]);
  const all = new Float32Array(buf), w = {};
  let at = 0;
  for (const { name, shape } of meta.weights) {
    const n = shape.reduce((a, b) => a * b, 1);
    w[name] = all.subarray(at, at + n);
    at += n;
  }
  return { meta, w };
}

// 브라우저 MediaPipe 결과 1프레임 → 관절 50개 (keypoints.from_web과 같음)
export function fromWeb(frame, meta) {
  const pts = Array.from({ length: 50 }, () => [0, 0, 0]);
  const { w, h, pose } = frame;
  if (pose) {
    const visKnown = pose.some(p => p[2] > 0);               // visibility를 안 채우면 전부 보이는 걸로 봄
    meta.pose_map.forEach((j, i) => {
      if (j === null) return;
      const [x, y, v0] = pose[j];
      const v = visKnown ? v0 : 1;
      if (v >= meta.vis_th) pts[i] = [x * w, y * h, v];
    });
    if (pts[2][2] > 0 && pts[5][2] > 0) {                   // 목 = 두 어깨 중점
      pts[1] = [(pts[2][0] + pts[5][0]) / 2, (pts[2][1] + pts[5][1]) / 2, Math.min(pts[2][2], pts[5][2])];
    }
  }
  [[8, frame.left], [29, frame.right]].forEach(([start, hand]) => {
    if (hand) hand.forEach(([x, y], k) => { pts[start + k] = [x * w, y * h, 1]; });
  });
  return pts;
}

// numpy.interp와 같음: 사이는 직선 보간, 양 끝은 가장 가까운 값
function interp(x, xp, fp) {
  if (x <= xp[0]) return fp[0];
  if (x >= xp[xp.length - 1]) return fp[fp.length - 1];
  let k = 1;
  while (xp[k] < x) k++;
  const t = (x - xp[k - 1]) / (xp[k] - xp[k - 1]);
  return fp[k - 1] + t * (fp[k] - fp[k - 1]);
}

// 안 잡힌 관절 채우기 (keypoints.fill_missing과 같음)
export function fillMissing(frames, rest) {
  const F = frames.map(f => f.map(p => [...p]));
  const n = F.length, t = [...Array(n).keys()];
  for (let j = 0; j < 8; j++) {
    const okT = t.filter(i => F[i][j][2] > 0);
    if (okT.length === 0 || okT.length === n) continue;
    const xs = okT.map(i => F[i][j][0]), ys = okT.map(i => F[i][j][1]);
    t.forEach(i => {
      if (F[i][j][2] > 0) return;
      F[i][j] = [interp(i, okT, xs), interp(i, okT, ys), 0.01];
    });
  }
  const shouldersOk = F[0][2][2] > 0 && F[0][5][2] > 0;
  const neck = F.map(f => [(f[2][0] + f[5][0]) / 2, (f[2][1] + f[5][1]) / 2]);
  const width = F.map(f => Math.hypot(f[2][0] - f[5][0], f[2][1] - f[5][1]));
  if (shouldersOk) {
    for (const j of [3, 4, 6, 7]) {
      if (F[0][j][2] > 0) continue;                          // 한 번도 안 보인 팔만 '손 내린 자세'로
      F.forEach((f, i) => { f[j] = [neck[i][0] + rest[j][0] * width[i], neck[i][1] + rest[j][1] * width[i], 0.01]; });
    }
  }
  for (const [start, wrist] of [[8, 7], [29, 4]]) {
    const ok = F.map(f => f[start][2] > 0);
    if (ok.every(Boolean) || F[0][wrist][2] <= 0) continue;
    const okT = t.filter(i => ok[i]);
    for (let k = 0; k < 21; k++) {
      const p = start + k;
      if (okT.length) {                                      // 손목 기준 손 모양을 보간해서 지금 손목에 붙임
        const rx = okT.map(i => F[i][p][0] - F[i][wrist][0]), ry = okT.map(i => F[i][p][1] - F[i][wrist][1]);
        t.forEach(i => {
          if (ok[i]) return;
          F[i][p] = [interp(i, okT, rx) + F[i][wrist][0], interp(i, okT, ry) + F[i][wrist][1], 0.01];
        });
      } else if (shouldersOk) {                              // 한 번도 안 잡힌 손: 내린 손 모양
        const sx = rest[p][0] - rest[wrist][0], sy = rest[p][1] - rest[wrist][1];
        F.forEach((f, i) => { f[p] = [f[wrist][0] + sx * width[i], f[wrist][1] + sy * width[i], 0.01]; });
      } else {
        F.forEach(f => { f[p] = [f[wrist][0], f[wrist][1], 0.01]; });
      }
    }
  }
  return F;
}

// 목 원점, 어깨너비로 나누기, 안 보이는 점은 0 (keypoints.normalize와 같음)
function normalize(pts, out, at) {
  const [nx, ny] = pts[1];
  let width = Math.hypot(pts[2][0] - pts[5][0], pts[2][1] - pts[5][1]);
  if (width < 1e-6) width = 1;
  pts.forEach(([x, y, c], i) => {
    out[at + 2 * i] = c > 0 ? (x - nx) / width : 0;
    out[at + 2 * i + 1] = c > 0 ? (y - ny) / width : 0;
  });
}

// 채운 프레임의 [start, end) 구간 → 60프레임 균등 추출 + 정규화 → (60 × 100)
function resample(F, start, end, meta) {
  const T = meta.frames, seq = new Float32Array(T * 100), step = (end - 1 - start) / (T - 1);
  for (let i = 0; i < T; i++) normalize(F[start + Math.round(i * step)], seq, i * 100);
  return seq;
}

// 녹화 프레임들 → 빠진 관절 채우기 → 60프레임 균등 추출 + 정규화 → (60 × 100)
export function toSequence(frames, meta) {
  const F = fillMissing(frames, meta.rest_pose);
  return resample(F, 0, F.length, meta);
}

const sigmoid = x => 1 / (1 + Math.exp(-x));

// LSTM(128) → Dense(단어 수, softmax). keras 게이트 순서: 입력 i, 망각 f, 후보 c, 출력 o
export function predict(seq, model) {
  const { w, meta } = model;
  const K = w.lstm_kernel, R = w.lstm_recurrent, B = w.lstm_bias;
  const [D, G] = meta.weights[0].shape, U = G / 4, T = meta.frames;
  let h = new Float32Array(U), c = new Float32Array(U);
  const z = new Float32Array(G);
  for (let t = 0; t < T; t++) {
    z.set(B);
    for (let d = 0; d < D; d++) {
      const x = seq[t * D + d];
      if (x === 0) continue;
      for (let g = 0, row = d * G; g < G; g++) z[g] += x * K[row + g];
    }
    for (let u = 0; u < U; u++) {
      const hv = h[u];
      if (hv === 0) continue;
      for (let g = 0, row = u * G; g < G; g++) z[g] += hv * R[row + g];
    }
    const h2 = new Float32Array(U), c2 = new Float32Array(U);
    for (let u = 0; u < U; u++) {
      const i = sigmoid(z[u]), f = sigmoid(z[U + u]), g = Math.tanh(z[2 * U + u]), o = sigmoid(z[3 * U + u]);
      c2[u] = f * c[u] + i * g;
      h2[u] = o * Math.tanh(c2[u]);
    }
    h = h2; c = c2;
  }
  const DK = w.dense_kernel, DB = w.dense_bias, N = DB.length;
  const logits = new Float64Array(N);
  for (let n = 0; n < N; n++) logits[n] = DB[n];
  for (let u = 0; u < U; u++) {
    const hv = h[u];
    for (let n = 0, row = u * N; n < N; n++) logits[n] += hv * DK[row + n];
  }
  let max = -Infinity;
  for (let n = 0; n < N; n++) max = Math.max(max, logits[n]);
  let sum = 0;
  for (let n = 0; n < N; n++) { logits[n] = Math.exp(logits[n] - max); sum += logits[n]; }
  for (let n = 0; n < N; n++) logits[n] /= sum;
  return logits;
}

// 상위 k개 [[단어, 확률], ...] (keypoints.top_k와 같음)
// candidates를 주면 그 안에서만 고름(학습). 전체에서 고를 때(대화)는 같은 수어 짝을 대표 단어로 합침
// weights(선택): 단어 → 곱할 값. 대화에서 공통 단어를 약하게 봐서 상황 단어가 자리를 뺏기지 않게 함
export function topK(probs, meta, k = 5, candidates = null, weights = null) {
  const labels = meta.labels;
  if (candidates) {
    const set = new Set(candidates);
    const ids = labels.map((w, i) => i).filter(i => set.has(labels[i]));
    const p = i => probs[i] * (weights && weights.has(labels[i]) ? weights.get(labels[i]) : 1);
    const total = ids.reduce((s, i) => s + p(i), 0);
    return ids.map(i => [labels[i], p(i) / total]).sort((a, b) => b[1] - a[1]).slice(0, k);
  }
  const p = Float64Array.from(probs), index = new Map(labels.map((w, i) => [w, i]));
  for (const [keep, ...drop] of meta.same_sign) {
    for (const d of drop) { p[index.get(keep)] += p[index.get(d)]; p[index.get(d)] = 0; }
  }
  return [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, k).map(i => [labels[i], p[i]]);
}

// ---------------- 문장 인식: 이어서 한 수어를 단어로 나누기 ----------------
// 방법 1: 양손이 잠깐 안 보이면(손을 내림) 거기서 끊음. 손을 내리면 카메라 밖으로 나가서 아예 안 잡힘
// 방법 2: 끊긴 구간 안에서는 여러 방식으로 잘라 보고, 단어마다 모델이 가장 확신하는 나누기를 고름
//         (점수 = 단어마다 log(후보 단어 중 가장 높은 확률) - WORD_COST. WORD_COST가 클수록 적게 나눔)
export const SENTENCE = {
  minPause: 6,       // 양손이 이만큼(프레임) 안 보이면 단어 경계 (30fps에서 0.2초)
  minPart: 10,       // 이보다 짧게 손이 보인 구간은 흘려보냄
  minWord: 12,       // 단어 하나 최소 길이 (프레임)
  maxWord: 66,       // 단어 하나 최대 길이 (프레임, 30fps에서 2.2초)
  step: 6,           // 경계를 이 간격으로만 찾음 (4보다 정확도는 거의 같고 3배 빠름)
  maxWords: 4,       // 구간 하나에서 최대 단어 수
  wordCost: 2.5,     // 가짜 문장 시험(0.3~2.5)에서 가장 덜 쪼개고 정답도 가장 많았던 값
  pad: 0,            // 손이 보이는 구간 양옆을 넓힐 프레임 수 (가짜 문장 시험에서는 효과가 없어서 0. 실제 연속 수어로 다시 볼 것)
};

// 손이 보이는 구간들 [[시작, 끝), ...] (방법 1)
export function splitByHands(frames, opt = SENTENCE) {
  const seen = frames.map(f => f[8][2] > 0 || f[29][2] > 0);
  const parts = [];
  let start = -1, gap = 0;
  seen.forEach((s, i) => {
    if (s) {
      if (start < 0) start = i;
      gap = 0;
    } else if (start >= 0 && ++gap >= opt.minPause) {
      parts.push([start, i - gap + 1]);
      start = -1;
    }
  });
  if (start >= 0) parts.push([start, seen.length - gap]);
  const kept = parts.filter(([s, e]) => e - s >= opt.minPart);
  // 양옆 넓히기: 옆 구간과 겹치지 않게 사이의 가운데까지만
  return kept.map(([s, e], i) => {
    const left = i ? Math.ceil((kept[i - 1][1] + s) / 2) : 0;
    const right = i < kept.length - 1 ? Math.floor((e + kept[i + 1][0]) / 2) : frames.length;
    return [Math.max(left, s - opt.pad), Math.min(right, e + opt.pad)];
  });
}

// 녹화 프레임(관절 50개) → 단어별 [{start, end, probs}] (방법 1 + 방법 2)
export function recognizeSentence(frames, model, candidates, opt = SENTENCE, weights = null) {
  const meta = model.meta, F = fillMissing(frames, meta.rest_pose);
  const set = new Set(candidates), ids = meta.labels.map((w, i) => i).filter(i => set.has(meta.labels[i]));
  const weightOf = ids.map(i => (weights && weights.has(meta.labels[i]) ? weights.get(meta.labels[i]) : 1));
  const cache = new Map();
  const judge = (s, e) => {                                 // 구간 하나를 인식해서 점수와 확률을 기억해 둠
    const key = s * 100000 + e;
    if (!cache.has(key)) {
      const probs = predict(resample(F, s, e, meta), model);
      let best = 0;
      ids.forEach((i, n) => { best = Math.max(best, probs[i] * weightOf[n]); });
      cache.set(key, { probs, score: Math.log(best + 1e-9) - opt.wordCost });
    }
    return cache.get(key);
  };
  const words = [];
  for (const [ps, pe] of splitByHands(frames, opt)) {
    const n = pe - ps;
    if (n < opt.minWord * 2) {                              // 둘로 나눌 수 없을 만큼 짧으면 단어 하나
      words.push({ start: ps, end: pe, probs: judge(ps, pe).probs });
      continue;
    }
    // 경계 후보: 시작, step 간격, 끝. best[k] = 처음부터 cuts[k]까지 가장 좋은 나누기 (단어 수별로)
    const cuts = [];
    for (let c = ps; c < pe; c += opt.step) cuts.push(c);
    cuts.push(pe);
    const best = cuts.map(() => new Array(opt.maxWords + 1).fill(null));
    best[0][0] = { score: 0, prev: -1 };
    for (let b = 1; b < cuts.length; b++) {
      for (let a = 0; a < b; a++) {
        const len = cuts[b] - cuts[a];
        if (len < opt.minWord || len > opt.maxWord) continue;
        for (let k = 0; k < opt.maxWords; k++) {
          if (!best[a][k]) continue;
          const score = best[a][k].score + judge(cuts[a], cuts[b]).score;
          if (!best[b][k + 1] || score > best[b][k + 1].score) best[b][k + 1] = { score, prev: a };
        }
      }
    }
    const last = best[cuts.length - 1];
    let k = -1;
    last.forEach((cell, i) => { if (cell && (k < 0 || cell.score > last[k].score)) k = i; });
    if (k < 0) {                                            // 길이 조건을 못 맞추면 통째로 단어 하나
      words.push({ start: ps, end: pe, probs: judge(ps, pe).probs });
      continue;
    }
    const found = [];
    for (let b = cuts.length - 1; k > 0; k--) {
      const a = best[b][k].prev;
      found.unshift({ start: cuts[a], end: cuts[b], probs: judge(cuts[a], cuts[b]).probs });
      b = a;
    }
    words.push(...found);
  }
  return words;
}

// 녹화 상태 안내 문구 (keypoints.quality_warnings와 같음)
export function qualityWarnings(frames, top1) {
  const anyHand = frames.some(f => f[8][2] > 0 || f[29][2] > 0);
  if (!anyHand) return ['손이 안 보였어요. 손이 화면 안에 보이게 해주세요'];
  if (top1 < 0.6) return ['정확도가 낮아요. 천천히 다시 한 번 해주세요'];
  return [];
}

export const show = (word, meta) => meta.display[word] || word;

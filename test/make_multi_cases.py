"""문장 인식 시험 데이터: 단어 녹화 2~4개를 이어 붙인 '가짜 문장' (단어 수별로 몇 개까지 쓸 만한지 보려고)

실행: venv\\Scripts\\python test\\make_multi_cases.py  →  test/multi_cases.json (공개 저장소에 올리지 않음)
- 정답을 아는 단계별 녹화 중 혼자 인식했을 때 정답이었던 것만 씀 (make_sentence_cases.py와 같은 기준)
- 단어 수(2, 3, 4)마다 같은 단계의 서로 다른 단어를 무작위로 60개 골라서
  (1) 바로 이어서, (2) 단어 사이에 손을 내린 것처럼 양손이 안 보이는 프레임 8개를 끼워서 붙임
"""
import os, sys, json, glob
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import keras
from keypoints import to_sequence, top_k, STAGES
from build_viewer import SESSIONS

STAGE_OF = {w: i for i, ws in enumerate(STAGES.values()) for w in ws}
model = keras.models.load_model(os.path.join(ROOT, 'model', 'fonly_model.keras'))
with open(os.path.join(ROOT, 'model', 'fonly_label2id.json'), encoding='utf-8') as f:
    id2label = {i: w for w, i in json.load(f).items()}

files = sorted(glob.glob(os.path.join(ROOT, 'recordings', '*.npz')))
names = [os.path.basename(f)[:-4] for f in files]
good = {}                                                  # 단어 → 혼자서 정답이었던 녹화 목록
for first, tag, plan in SESSIONS:
    k = names.index(first)
    for word, n in plan:
        picks = [names.index(x) for x in n] if isinstance(n, list) else list(range(k, k + n))
        for k in picks:
            with np.load(files[k]) as d:
                raw = d['raw'].astype(np.float32)
            stage_words = list(STAGES.values())[STAGE_OF[word]]
            probs = model.predict(to_sequence(list(raw))[None], verbose=0)[0]
            if top_k(probs, id2label, 1, stage_words)[0][0] == word:
                good.setdefault(word, []).append(raw)
        k += 1


def blank(raw, n):
    """손을 내린 것처럼: 몸은 그대로, 양손은 안 보이는 프레임 n개"""
    f = raw[-1].copy()
    f[8:50] = 0
    return np.repeat(f[None], n, axis=0)


rng = np.random.default_rng(0)
by_stage = {}
for w in good:
    by_stage.setdefault(STAGE_OF[w], []).append(w)
stages = [s for s, ws in by_stage.items() if len(ws) >= 4]
cases = []
for n in (2, 3, 4):
    for _ in range(60):
        s = stages[rng.integers(len(stages))]
        words = list(rng.choice(by_stage[s], n, replace=False))
        clips = [good[w][rng.integers(len(good[w]))] for w in words]
        for gap in (0, 8):
            parts = []
            for i, c in enumerate(clips):
                if i and gap:
                    parts.append(blank(clips[i - 1], gap))
                parts.append(c)
            cases.append({'words': [str(w) for w in words], 'gap': gap, 'stage': int(s),
                          'raw': np.round(np.concatenate(parts).astype(np.float64), 2).tolist()})
with open(os.path.join(ROOT, 'test', 'multi_cases.json'), 'w', encoding='utf-8') as f:
    json.dump(cases, f, ensure_ascii=False)
print('가짜 문장', len(cases), '개 (단어 2·3·4개 × 60 × 이어 붙임/손 내림)')

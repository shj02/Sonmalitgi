"""문장 인식 시험 데이터 만들기: 단어 녹화 두 개를 이어 붙인 '가짜 문장'

실행: venv\\Scripts\\python test\\make_sentence_cases.py  →  test/sentence_cases.json (공개 저장소에 올리지 않음)
- 정답을 아는 단계별 녹화 중, 혼자 인식했을 때 정답이었던 것만 씀
- 같은 단계의 서로 다른 두 단어를 (1) 바로 이어서, (2) 손을 내린 것처럼 양손이 안 보이는 프레임을 끼워서 붙임
"""
import os, sys, json, glob, itertools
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
good = {}                                                  # 단어 → 혼자서 정답이었던 녹화(관절) 목록
for first, tag, plan in SESSIONS:
    k = names.index(first)
    for word, n in plan:
        picks = [names.index(x) for x in n] if isinstance(n, list) else list(range(k, k + n))
        for k in picks:
            with np.load(files[k]) as d:
                raw = d['raw'].astype(np.float32)
            probs = model.predict(to_sequence(list(raw))[None], verbose=0)[0]
            stage_words = list(STAGES.values())[STAGE_OF[word]]
            if word in stage_words and top_k(probs, id2label, 1, stage_words)[0][0] == word:
                good.setdefault(word, []).append(raw)
        k += 1

def blank(raw, n):
    """손을 내린 것처럼: 몸은 그대로, 양손은 안 보이는 프레임 n개"""
    f = raw[-1].copy()
    f[8:50] = 0
    return np.repeat(f[None], n, axis=0)

cases = []
for stage_words in STAGES.values():
    words = [w for w in stage_words if w in good]
    for a, b in itertools.permutations(words, 2):
        ra, rb = good[a][0], good[b][-1]
        for gap in (0, 8):
            raw = np.concatenate([ra, blank(ra, gap), rb]) if gap else np.concatenate([ra, rb])
            cases.append({'words': [a, b], 'gap': gap, 'stage': STAGE_OF[a],
                          'raw': np.round(raw.astype(np.float64), 2).tolist()})
with open(os.path.join(ROOT, 'test', 'sentence_cases.json'), 'w', encoding='utf-8') as f:
    json.dump(cases, f, ensure_ascii=False)
print('단어별 정답 녹화 수:', {w: len(v) for w, v in good.items()})
print('가짜 문장', len(cases), '개 (바로 이어 붙임 / 손 내림 끼움 반반)')

"""브라우저(GitHub Pages)용 파일 만들기

실행: venv\\Scripts\\python export_web.py
  docs/model/sign_model.bin   LSTM·Dense 가중치 (float32, 아래 순서대로 이어 붙임)
  docs/model/sign_model.json  가중치 모양, 단어 목록, 손 내린 자세, 단계 단어 등
  test/cases.json             JS 계산이 파이썬과 같은지 비교할 시험 데이터 (공개 저장소에 올리지 않음)
"""
import os, json, glob
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import keras

from keypoints import (to_sequence, from_web, top_k, quality_warnings, rest_pose,
                       STAGES, DISPLAY, SAME_SIGN, POSE_MAP, VIS_TH, T)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'docs', 'model')
TEST = os.path.join(HERE, 'test')

model = keras.models.load_model(os.path.join(HERE, 'model', 'fonly_model.keras'))
with open(os.path.join(HERE, 'model', 'fonly_label2id.json'), encoding='utf-8') as f:
    label2id = json.load(f)
labels = [None] * len(label2id)
for w, i in label2id.items():
    labels[i] = w
id2label = dict(enumerate(labels))

# ---- 가중치
names = ['lstm_kernel', 'lstm_recurrent', 'lstm_bias', 'dense_kernel', 'dense_bias']
arrays = [np.asarray(w.numpy(), np.float32) for w in model.weights]
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, 'sign_model.bin'), 'wb') as f:
    for a in arrays:
        f.write(a.tobytes())                                     # C 순서 (행 우선)
meta = {
    'weights': [{'name': n, 'shape': list(a.shape)} for n, a in zip(names, arrays)],
    'gate_order': 'i,f,c,o (keras LSTM, tanh / sigmoid)',
    'frames': T, 'pose_map': POSE_MAP, 'vis_th': VIS_TH,
    'labels': labels,
    'rest_pose': np.round(rest_pose().astype(np.float64), 5).tolist(),
    'stages': [{'name': n.split(' ', 1)[1], 'words': ws} for n, ws in STAGES.items()],
    'display': DISPLAY, 'same_sign': SAME_SIGN,
}
with open(os.path.join(OUT, 'sign_model.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False)

# ---- 시험 데이터: 저장된 녹화(관절) → 파이썬이 계산한 확률·결과
stage_names = list(STAGES)
cases = []
for path in sorted(glob.glob(os.path.join(HERE, 'recordings', '*.npz')))[-24:]:
    with np.load(path) as d:
        raw = d['raw'].astype(np.float32)
    probs = model.predict(to_sequence(list(raw))[None], verbose=0)[0]
    stage = len(cases) % len(stage_names)
    res_stage = top_k(probs, id2label, 5, STAGES[stage_names[stage]])
    res_all = top_k(probs, id2label, 5)
    cases.append({'name': os.path.basename(path), 'raw': np.round(raw.astype(np.float64), 4).tolist(),
                  'stage': stage, 'probs_top': [[int(i), float(probs[i])] for i in np.argsort(probs)[::-1][:10]],
                  'stage_top': res_stage, 'all_top': res_all,
                  'warnings': quality_warnings(list(raw), res_stage[0][1])})

# 웹 형식 프레임 → (50, 3) 변환 시험 (가짜 좌표, visibility 있음/없음 둘 다)
rng = np.random.default_rng(0)
web_cases = []
for vis_known in (True, False):
    fr = {'w': 1280, 'h': 720,
          'pose': [[float(x), float(y), float(v) if vis_known else 0.0] for x, y, v in rng.random((33, 3))],
          'left': rng.random((21, 2)).tolist(), 'right': None}
    web_cases.append({'frame': fr, 'pts': from_web(fr).astype(np.float64).tolist()})

os.makedirs(TEST, exist_ok=True)
with open(os.path.join(TEST, 'cases.json'), 'w', encoding='utf-8') as f:
    json.dump({'cases': cases, 'web_cases': web_cases}, f, ensure_ascii=False)
size = os.path.getsize(os.path.join(OUT, 'sign_model.bin')) / 1e6
print(f'가중치 {size:.1f}MB, 단어 {len(labels)}개, 시험 녹화 {len(cases)}개')

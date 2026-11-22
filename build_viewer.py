"""학습 데이터 vs 웹캠 녹화를 뼈대 애니메이션으로 나란히 보는 viewer.html 만들기

실행: venv\\Scripts\\python build_viewer.py
  → viewer.html (정확도 요약) + viewer_data/stage1~6.json (단계별 뼈대 좌표, 고른 단계만 불러옴)
보기: 로컬 서버로 열어야 함 (file://로 열면 단계 데이터를 못 불러옴)
"""
import os, glob, json
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import keras
from keypoints import to_sequence, top_k, show, STAGES, T

HERE = os.path.dirname(os.path.abspath(__file__))
# 서비스 95단어 샘플이 있으면 그걸, 없으면 카페 단어 샘플을 씀
SAMPLE_FILES = [os.path.join(HERE, 'model', f) for f in ('service_samples.npz', 'compare_samples.npz')]
DATA_DIR = os.path.join(HERE, 'viewer_data')
MAX_SEN = 6                       # 단어마다 문장에서 자른 샘플은 최대 6개만

# 웹캠 녹화 묶음: (첫 파일 이름, 이름표, [(단어, 횟수), ...]) — 이 순서대로 찍은 것
CAFE = [('커피', 3), ('주세요', 3), ('카드', 3), ('돈', 3), ('계산', 3)]
SESSIONS = [
    ('20261026_181124', '5단계 1차', CAFE),
    ('20261027_095638', '5단계 2차', CAFE),
    ('20261027_111344', '1단계 1차', [('안녕하세요', 3), ('반갑다', 3), ('감사합니다', 3), ('미안합니다', 3), ('괜찮다', 3)]),
    ('20261027_131530', '2단계 1차', [('이름', 3), ('나', 3), ('당신', 3), ('나이', 3), ('학교', 3)]),
    ('20261027_132314', '3단계 1차', [('좋다', 4), ('싫다', 3), ('슬프다', 3), ('행복', 4), ('화나다', 3)]),
    # 4단계: 가족·엄마·형·누나·친구 모두 여러 번 찍어서 단어마다 마지막 3개만 씀
    ('20261027_133157', '4단계 1차', [
        ('가족', ['20261027_133157', '20261027_133207', '20261027_133217']),
        ('엄마', ['20261027_133356', '20261027_133401', '20261027_133425']),
        ('형', ['20261027_133625', '20261027_133629', '20261027_133633']),
        ('누나', ['20261027_133824', '20261027_133839', '20261027_133848']),
        ('친구', ['20261027_134057', '20261027_134101', '20261027_134105'])]),
    # 6단계: 버스는 7번 찍어서 마지막 3개만 씀
    ('20261027_135321', '6단계 1차', [
        ('지하철', 3),
        ('버스', ['20261027_135532', '20261027_135539', '20261027_135544']),
        ('타다', ['20261027_135649', '20261027_135654', '20261027_135658']),
        ('내리다', 3), ('어디', 3)]),
    # 5단계 3차 (손 내린 자세 버그 고친 뒤): 커피는 7번, 돈은 4번 찍어서 마지막 3개만 씀
    ('20261027_140358', '5단계 3차', [
        ('커피', 3), ('주세요', 3), ('카드', 3),
        ('돈', ['20261027_140508', '20261027_140511', '20261027_140514']),
        ('계산', 3)]),
]


def r2(a):
    return np.round(a.astype(np.float64), 3).tolist()


def load_train():
    path = next(f for f in SAMPLE_FILES if os.path.exists(f))
    d = np.load(path)
    train, rng = [], np.random.default_rng(0)
    for w in dict.fromkeys(d['label'].tolist()):
        for src in ('word', 'sen'):
            idx = np.where((d['label'] == w) & (d['src'] == src))[0]
            if src == 'sen' and len(idx) > MAX_SEN:
                idx = np.sort(rng.choice(idx, MAX_SEN, replace=False))
            for i in idx:
                train.append({'word': w, 'src': src, 'person': str(d['person'][i]),
                              'xy': r2(d['X'][i].reshape(T, 50, 2))})
    print('학습 샘플 파일:', os.path.basename(path))
    return train


def load_cam():
    model = keras.models.load_model(os.path.join(HERE, 'model', 'fonly_model.keras'))
    with open(os.path.join(HERE, 'model', 'fonly_label2id.json'), encoding='utf-8') as f:
        id2label = {i: w for w, i in json.load(f).items()}
    stage_of = {w: n for n, ws in STAGES.items() for w in ws}
    files = sorted(glob.glob(os.path.join(HERE, 'recordings', '*.npz')))
    names = [os.path.basename(f)[:-4] for f in files]
    cam = []
    for first, tag, plan in SESSIONS:
        k = names.index(first)
        for w, n in plan:
            # n = 횟수(이어서 찍은 것) 또는 파일 이름 목록(다시 찍은 게 섞여서 골라 쓴 것)
            picks = [names.index(x) for x in n] if isinstance(n, list) else list(range(k, k + n))
            for k in picks:
                r = np.load(files[k])['raw']
                pick = np.linspace(0, len(r) - 1, T).round().astype(int)
                miss = (r[pick][:, [8, 29], 2] <= 0).tolist()      # 원래 안 잡혀서 채운 손 (왼, 오)
                seq = to_sequence(list(r))
                probs = model.predict(seq[None], verbose=0)[0]
                res = top_k(probs, id2label, 3, STAGES[stage_of[w]])
                pred = [[show(x), round(q, 3)] for x, q in res]           # 화면 표시용 이름
                cam.append({'word': w, 'name': names[k], 'tag': tag, 'frames': len(r),
                            'pred': pred, 'ok': res[0][0] == w,
                            'xy': r2(seq.reshape(T, 50, 2)), 'miss': miss})
            k += 1
    return cam


def build():
    train, cam = load_train(), load_cam()
    os.makedirs(DATA_DIR, exist_ok=True)
    stages = []
    for n, (name, ws) in enumerate(STAGES.items(), 1):
        part = {'train': [t for t in train if t['word'] in ws], 'cam': [c for c in cam if c['word'] in ws]}
        with open(os.path.join(DATA_DIR, f'stage{n}.json'), 'w', encoding='utf-8') as f:
            json.dump(part, f, ensure_ascii=False)
        stages.append({'name': name, 'file': f'viewer_data/stage{n}.json', 'words': ws,
                       'has_train': sorted({t['word'] for t in part['train']})})
    summary = [{k: c[k] for k in ('word', 'name', 'tag', 'frames', 'pred', 'ok')} for c in cam]

    html = open(os.path.join(HERE, 'viewer_template.html'), encoding='utf-8').read()
    html = html.replace('/*INDEX*/null', json.dumps({'stages': stages, 'summary': summary}, ensure_ascii=False))
    with open(os.path.join(HERE, 'viewer.html'), 'w', encoding='utf-8') as f:
        f.write(html)
    for s in stages:
        print(f"{s['name']}: 학습 샘플 있는 단어 {len(s['has_train'])}/{len(s['words'])}")
    print(f'웹캠 녹화 {len(cam)}개 → viewer.html')


if __name__ == '__main__':
    build()

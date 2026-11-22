"""손말잇기: MediaPipe 결과 → 학습 데이터(OpenPose)와 같은 모양으로 바꾸기

학습 때 한 프레임 = 관절 50개 × (x, y, 신뢰도)
  0~7   : OpenPose pose 앞 8개 (0 코, 1 목, 2 오른어깨, 3 오른팔꿈치, 4 오른손목, 5 왼어깨, 6 왼팔꿈치, 7 왼손목)
  8~28  : 왼손 21개
  29~49 : 오른손 21개
손 21점 순서는 MediaPipe와 OpenPose가 같아요 (0 손목, 1~4 엄지, 5~8 검지, 9~12 중지, 13~16 약지, 17~20 새끼)
"""
import numpy as np

T = 60

# OpenPose pose 번호 → MediaPipe Pose(33점) 번호. 목(1)은 MediaPipe에 없어서 두 어깨의 중점으로 계산
POSE_MAP = [0, None, 12, 14, 16, 11, 13, 15]
VIS_TH = 0.5          # MediaPipe visibility가 이보다 낮으면 '안 보임'(신뢰도 0) 처리

# 같은 수어인 짝은 하나만 남김 (2026-10-27 웹캠·학습 샘플 확인): 감사→감사합니다, 죄송→미안합니다, 저→나
# 서비스 단어 91개 (95개에서 감사·죄송·저·냉커피 뺌)
STAGES = {
    '1 인사·안부': ['안녕하세요', '반갑다', '감사합니다', '미안합니다', '괜찮다', '수고', '만나다'],
    '2 자기소개': ['이름', '나', '당신', '나이', '학교', '회사', '사람', '누구', '서울'],
    '3 감정·일상': ['좋다', '싫다', '슬프다', '행복', '화나다', '나쁘다', '피곤하다', '아프다', '배고프다',
                 '졸리다', '힘들다', '춥다', '따뜻하다', '재미없다', '오늘', '하루', '밤', '약속'],
    '4 가족·사람': ['가족', '엄마', '형', '누나', '여동생', '남편', '아내', '친구', '할머니', '할아버지',
                 '외할머니', '작은엄마', '큰아버지', '아이'],
    # 냉커피는 커피와 계속 헷갈려서 레슨에서 뺌 (대화에서는 커피 + 차다를 LLM이 '차가운 커피'로 해석)
    '5 카페·음식': ['카페', '커피', '음료수', '밥', '주세요', '얼마', '돈', '카드', '계산',
                 '영수증', '사다', '만원'],
    '6 장소·교통': ['지하철', '버스', '택시', '기차', '공항', '서울역', '표', '교통카드', '타다', '내리다',
                 '갈아타다', '도착', '어디', '여기', '저기', '길', '왼쪽', '오른쪽', '사거리', '신호등',
                 '횡단보도', '좌회전', '우회전', '가다', '오다', '병원', '은행', '화장실', '편의점',
                 '백화점', '지도'],
}

# 모델 단어 → 화면에 보여줄 말 (모델 단어 이름은 형태소라서 어색한 것만)
# 형·누나는 손위 형제 수어라서 오빠·언니도 같은 수어 (언니는 모델 단어에 없음)
# 감사합니다·미안합니다·괜찮다는 한국수어누리사전의 표제어(올바른 뜻)에 맞춤
DISPLAY = {'수고': '수고했습니다', '형': '형/오빠', '누나': '누나/언니',
           '감사합니다': '감사하다', '미안합니다': '미안하다, 죄송하다', '괜찮다': '괜찮아',
           '아니다': '아니요', '그렇다': '네',            # 모델에 '네·아니요'가 없어서 같은 뜻 단어로 대신함
           '작은엄마': '작은 엄마, 숙모', '큰아버지': '큰아버지, 백부'}

# 전체 3,086개에서 고를 때(LLM 대화) 같은 수어로 보고 확률을 합칠 짝. 앞 단어가 대표
SAME_SIGN = [('감사합니다', '감사'), ('미안합니다', '죄송'), ('나', '저'), ('형', '오빠')]


def show(word):
    return DISPLAY.get(word, word)


def to_openpose(result, w, h, swap_hands=False):
    """HolisticLandmarker 결과 1프레임 → (50, 3) 픽셀 좌표 + 신뢰도 (안 보이면 0, 0, 0)

    MediaPipe는 0~1 비율 좌표라서 픽셀로 바꿔요 (가로세로 비율이 달라서 그냥 쓰면 어깨 너비 정규화가 틀어짐)
    """
    pts = np.zeros((50, 3), np.float32)
    pose = result.pose_landmarks
    if pose:
        for i, j in enumerate(POSE_MAP):
            if j is None:
                continue
            lm = pose[j]
            if (lm.visibility or 0) >= VIS_TH:
                pts[i] = (lm.x * w, lm.y * h, lm.visibility)
        if pts[2, 2] > 0 and pts[5, 2] > 0:                       # 목 = 두 어깨 중점
            pts[1] = ((pts[2, 0] + pts[5, 0]) / 2, (pts[2, 1] + pts[5, 1]) / 2,
                      min(pts[2, 2], pts[5, 2]))
    left, right = result.left_hand_landmarks, result.right_hand_landmarks
    if swap_hands:
        left, right = right, left
    for start, hand in ((8, left), (29, right)):
        if hand:
            for k, lm in enumerate(hand):
                pts[start + k] = (lm.x * w, lm.y * h, 1.0)
    return pts


def from_web(frame):
    """브라우저(MediaPipe 웹 버전)가 보낸 1프레임 → (50, 3). to_openpose와 같은 규칙

    frame = {'w': 영상 가로, 'h': 세로, 'pose': [[x, y, visibility] × 33] 또는 None,
             'left': [[x, y] × 21] 또는 None, 'right': 같은 모양}  (x, y는 0~1 비율)
    """
    w, h = float(frame['w']), float(frame['h'])
    pts = np.zeros((50, 3), np.float32)
    pose = frame.get('pose')
    if pose:
        vis_known = any(p[2] > 0 for p in pose)                  # visibility를 안 채워 보내면 전부 보이는 걸로 봄
        for i, j in enumerate(POSE_MAP):
            if j is None:
                continue
            x, y, v = pose[j]
            v = v if vis_known else 1.0
            if v >= VIS_TH:
                pts[i] = (x * w, y * h, v)
        if pts[2, 2] > 0 and pts[5, 2] > 0:                       # 목 = 두 어깨 중점
            pts[1] = ((pts[2, 0] + pts[5, 0]) / 2, (pts[2, 1] + pts[5, 1]) / 2,
                      min(pts[2, 2], pts[5, 2]))
    for start, key in ((8, 'left'), (29, 'right')):
        hand = frame.get(key)
        if hand:
            for k, (x, y) in enumerate(hand):
                pts[start + k] = (x * w, y * h, 1.0)
    return pts


def normalize(pts):
    """학습 때랑 똑같은 정규화 (fonly_server.py의 normalize 그대로)"""
    xy = pts[:, :2].copy()
    neck = pts[1, :2]
    width = np.linalg.norm(pts[2, :2] - pts[5, :2])
    if width < 1e-6:
        width = 1.0
    xy = (xy - neck) / width
    xy[pts[:, 2] <= 0] = 0
    return xy.reshape(-1)                                         # (100,)


_REST = None


def rest_pose():
    """학습 데이터에서 손을 내리고 가만히 있을 때의 평균 위치 (50, 2), 정규화 좌표.
    model/rest_pose.npy (service_samples.npz의 손목이 아래에 멈춰 있는 프레임 평균으로 만듦)"""
    global _REST
    if _REST is None:
        import os
        _REST = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model', 'rest_pose.npy'))
    return _REST


def _interp(t_all, t_ok, v_ok):
    """t_ok 시점 값(v_ok: (n, ...))으로 t_all 전체 채우기. 사이는 직선 보간, 양 끝은 가장 가까운 값 유지"""
    flat = v_ok.reshape(len(t_ok), -1)
    out = np.stack([np.interp(t_all, t_ok, flat[:, c]) for c in range(flat.shape[1])], axis=1)
    return out.reshape((len(t_all),) + v_ok.shape[1:])


def fill_missing(frames):
    """안 잡힌 관절 채우기. 학습 데이터(OpenPose)는 손이 (0,0)으로 빠진 적이 한 번도 없어서
    웹캠에서 놓친 프레임을 그대로 0으로 두면 모델이 처음 보는 입력이 됨

    - 상체 8개: 관절마다 앞뒤 프레임으로 보간
    - 한 번도 안 보인 팔(팔꿈치·손목): 손을 내려서 화면 밖에 있는 것 → 학습 데이터의 '손 내린 자세' 위치에 둠
      (0으로 두면 정규화 후 목 위치(0,0)가 돼서 '손을 목에 붙인 자세'로 읽힘)
    - 손: 손목 기준 상대 모양을 보간한 뒤 지금 손목 위치에 붙임 (손 모양은 유지, 위치는 팔을 따라감)
          한 번도 안 잡힌 손은 '손 내린 자세'의 손 모양을 손목에 붙임
    """
    F = np.array(frames, np.float32).copy()                        # (n, 50, 3)
    t = np.arange(len(F))
    for j in range(8):
        ok = F[:, j, 2] > 0
        if ok.any() and not ok.all():
            F[~ok, j, :2] = _interp(t[~ok], t[ok], F[ok, j, :2])
            F[~ok, j, 2] = 0.01
    rest = rest_pose()
    shoulders_ok = F[0, 2, 2] > 0 and F[0, 5, 2] > 0
    if shoulders_ok:
        neck = (F[:, 2, :2] + F[:, 5, :2]) / 2                     # (n, 2)
        width = np.linalg.norm(F[:, 2, :2] - F[:, 5, :2], axis=1, keepdims=True)
        for j in (3, 4, 6, 7):
            if F[0, j, 2] <= 0:                                    # 보간 뒤에도 0 = 한 번도 안 보임
                F[:, j, :2] = neck + rest[j] * width
                F[:, j, 2] = 0.01
    for start, wrist in ((8, 7), (29, 4)):                         # 왼손 ↔ 왼손목(7), 오른손 ↔ 오른손목(4)
        hand = F[:, start:start + 21]
        ok = hand[:, 0, 2] > 0
        if ok.all() or F[0, wrist, 2] <= 0:                        # 다 잡혔거나 손목도 없으면 그대로
            continue
        base = F[:, wrist, None, :2]                               # (n, 1, 2)
        if ok.any():
            rel = _interp(t[~ok], t[ok], hand[ok, :, :2] - base[ok])
            hand[~ok, :, :2] = rel + base[~ok]
        elif shoulders_ok:
            shape = rest[start:start + 21] - rest[wrist]               # 내린 손 모양 (손목 기준, 어깨너비 단위)
            hand[:, :, :2] = base + shape[None] * width[:, None]
        else:
            hand[:, :, :2] = base
        hand[~ok, :, 2] = 0.01
    return F


def to_sequence(frames):
    """녹화한 프레임들 [(50,3), ...] → 빠진 관절 채우기 → 60프레임 균등 추출 + 정규화 → (60, 100)"""
    F = fill_missing(frames)
    pick = np.linspace(0, len(F) - 1, T).round().astype(int)
    return np.stack([normalize(F[k]) for k in pick]).astype(np.float32)


# 경고 기준 (2026-10-27, 정답 아는 웹캠 녹화 122개로 정함)
# - 녹화 길이·손 잡힌 비율은 정답/오답 차이가 거의 없어서 뺌 (손 내린 자세 버그 고친 뒤)
# - 1등 확률 60% 미만: 경고 14개 중 10개가 실제 오답 (오답 23개 중 10개 잡음, 헛경고 4개)
MIN_TOP1 = 0.6


def quality_warnings(frames, top1_prob):
    """녹화 상태 확인 → 사용자에게 보여줄 안내 문구 목록 (문제 없으면 빈 목록)"""
    F = np.asarray(frames)
    warns = []
    if not ((F[:, 8, 2] > 0).any() or (F[:, 29, 2] > 0).any()):   # 손이 한 번도 안 잡힘 → 무조건 틀림
        warns.append('손이 안 보였어요. 손이 화면 안에 보이게 해주세요')
    elif top1_prob < MIN_TOP1:
        warns.append('정확도가 낮아요. 천천히 다시 한 번 해주세요')
    return warns


def top_k(probs, id2label, k=5, candidates=None):
    """확률에서 상위 k개 [(단어, 확률), ...]. candidates(단어 목록)를 주면 그 안에서만 고름 (레슨·퀴즈)
    전체에서 고를 때(대화)는 같은 수어 짝(SAME_SIGN)을 대표 단어로 합침.
    레슨에서는 안 합침: 형+오빠를 합쳤더니 누나 녹화 하나가 형으로 뒤집혀서 오히려 손해였음"""
    if candidates:
        ids = [i for i, w in id2label.items() if w in set(candidates)]
        p = probs[ids] / probs[ids].sum()                         # 후보 안에서 다시 100%로 맞춤
        order = np.argsort(p)[::-1][:k]
        return [(id2label[ids[o]], float(p[o])) for o in order]
    probs = probs.copy()
    label2id = {w: i for i, w in id2label.items()}
    for keep, *drop in SAME_SIGN:
        for d in drop:
            probs[label2id[keep]] += probs[label2id[d]]
            probs[label2id[d]] = 0
    order = np.argsort(probs)[::-1][:k]
    return [(id2label[o], float(probs[o])) for o in order]

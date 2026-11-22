"""손말잇기: 웹캠으로 수어 인식 테스트

실행: venv\\Scripts\\python webcam_test.py

키
  SPACE : 녹화 시작 / 끝 (끝나면 바로 인식 결과 표시)
  0~6   : 후보 범위 (0 = 전체 3,086단어, 1~6 = 그 단계 단어 안에서만)
  M     : MediaPipe에 좌우 뒤집은 영상 넣기 (좌우 문제 확인용)
  H     : 왼손/오른손 바꾸기 (좌우 문제 확인용)
  Q/ESC : 종료
"""
import os, sys, json, time, urllib.request
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageDraw, ImageFont
import keras

from keypoints import to_openpose, to_sequence, top_k, show, quality_warnings, STAGES

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, 'model')
REC_DIR = os.path.join(HERE, 'recordings')
MP_TASK = os.path.join(MODEL_DIR, 'holistic_landmarker.task')
MP_URL = ('https://storage.googleapis.com/mediapipe-models/holistic_landmarker/'
          'holistic_landmarker/float16/latest/holistic_landmarker.task')
FONT = ImageFont.truetype('C:/Windows/Fonts/malgun.ttf', 26)
FONT_S = ImageFont.truetype('C:/Windows/Fonts/malgun.ttf', 18)
MIN_FRAMES = 15
STAGE_NAMES = list(STAGES)


def load_all():
    if not os.path.exists(MP_TASK):
        print('MediaPipe 모델 다운로드 중 (처음 한 번만)...')
        urllib.request.urlretrieve(MP_URL, MP_TASK)
    model = keras.models.load_model(os.path.join(MODEL_DIR, 'fonly_model.keras'))
    with open(os.path.join(MODEL_DIR, 'fonly_label2id.json'), encoding='utf-8') as f:
        id2label = {i: w for w, i in json.load(f).items()}
    opts = vision.HolisticLandmarkerOptions(base_options=BaseOptions(model_asset_path=MP_TASK),
                                            running_mode=vision.RunningMode.VIDEO,
                                            min_hand_landmarks_confidence=0.3)
    return model, id2label, vision.HolisticLandmarker.create_from_options(opts)


def draw_text(img, lines):
    """한글은 cv2.putText로 안 나와서 PIL로 그림. lines = [(x, y, 글자, 색, 작은글씨?), ...]"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for x, y, s, color, small in lines:
        d.text((x, y), s, font=FONT_S if small else FONT, fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def main():
    model, id2label, landmarker = load_all()
    stage_words = {i + 1: STAGES[n] for i, n in enumerate(STAGE_NAMES)}
    os.makedirs(REC_DIR, exist_ok=True)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit('웹캠을 못 열었어요')

    mirror_input, swap_hands, stage = False, False, 0
    recording, frames, last_frames, last_probs, result_lines, warn_lines = False, [], [], None, [], []
    last_ts, t_prev, fps = 0, time.time(), 0.0

    def predict():
        nonlocal result_lines, warn_lines
        cands = stage_words.get(stage)
        res = top_k(last_probs, id2label, 5, cands)
        scope = '전체 3,086단어' if not cands else STAGE_NAMES[stage - 1]
        result_lines = [f'[{scope}]'] + [f'{i + 1}. {show(w)}  {p * 100:.1f}%' for i, (w, p) in enumerate(res)]
        warn_lines = quality_warnings(last_frames, res[0][1])
        print(' | '.join(result_lines + warn_lines))
        return res

    while True:
        ok, cam = cap.read()
        if not ok:
            break
        h, w = cam.shape[:2]
        inp = cv2.flip(cam, 1) if mirror_input else cam
        ts = max(int(time.monotonic() * 1000), last_ts + 1)
        last_ts = ts
        rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(inp, cv2.COLOR_BGR2RGB))
        pts = to_openpose(landmarker.detect_for_video(rgb, ts), w, h, swap_hands)
        if recording:
            frames.append(pts)

        # 화면은 항상 거울 모드로 보여줌 (보는 사람 편하게)
        disp = cv2.flip(cam, 1)
        dx = (lambda x: x) if mirror_input else (lambda x: w - x)
        for i, (x, y, c) in enumerate(pts):
            if c > 0:
                color = (0, 200, 255) if i < 8 else ((255, 120, 0) if i < 29 else (0, 0, 255))
                cv2.circle(disp, (int(dx(x)), int(y)), 4 if i < 8 else 3, color, -1)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        lines = []
        # 손목에 L / R 표시: 내 진짜 오른손에 R이 떠야 학습 데이터(OpenPose)와 같은 방향
        for idx, tag, col in ((8, 'L(왼손)', (255, 160, 60)), (29, 'R(오른손)', (255, 60, 60)),
                              (2, 'R어깨', (255, 220, 0)), (5, 'L어깨', (255, 220, 0))):
            if pts[idx, 2] > 0:
                lines.append((int(dx(pts[idx, 0])) - 20, int(pts[idx, 1]) + 8, tag, col, True))
        status = f'● 녹화 중 {len(frames)}프레임' if recording else 'SPACE: 녹화 시작'
        lines.append((15, 10, status, (255, 60, 60) if recording else (255, 255, 255), False))
        scope = '전체' if stage == 0 else STAGE_NAMES[stage - 1]
        lines.append((15, 45, f'후보: {scope} (0~6) | M 입력뒤집기: {"ON" if mirror_input else "OFF"} | '
                              f'H 손바꾸기: {"ON" if swap_hands else "OFF"} | {fps:.0f}fps', (220, 220, 220), True))
        for i, s in enumerate(result_lines):
            lines.append((15, h - 30 - 34 * (len(result_lines) - i), s,
                          (120, 255, 120) if i == 1 else (255, 255, 255), False))
        top = h - 30 - 34 * len(result_lines) - 10                # 결과 위에 안내 문구 (노란색)
        for i, s in enumerate(warn_lines):
            lines.append((15, top - 32 * (len(warn_lines) - i), '⚠ ' + s, (255, 210, 0), False))
        disp = draw_text(disp, lines)
        cv2.imshow('sonmalitgi webcam test', disp)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord(' '):
            if not recording:
                recording, frames = True, []
            else:
                recording = False
                if len(frames) < MIN_FRAMES:
                    result_lines, warn_lines = [f'너무 짧아요 ({len(frames)}프레임). 다시 해주세요'], []
                    continue
                last_frames = frames
                seq = to_sequence(frames)
                last_probs = model.predict(seq[None], verbose=0)[0]
                res = predict()
                name = time.strftime('%Y%m%d_%H%M%S')
                np.savez_compressed(os.path.join(REC_DIR, f'{name}.npz'), raw=np.stack(frames), seq=seq,
                                    mirror_input=mirror_input, swap_hands=swap_hands,
                                    top5=np.array([w_ for w_, _ in res]))
        elif ord('0') <= key <= ord('6'):
            stage = key - ord('0')
            if last_probs is not None:
                predict()
        elif key == ord('m'):
            mirror_input = not mirror_input
        elif key == ord('h'):
            swap_hands = not swap_hands

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == '__main__':
    main()

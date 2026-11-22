"""손말잇기 로컬 개발 서버

화면과 수어 인식은 브라우저(docs 폴더)에서 돌아가서 서버가 필요 없음. 이 서버가 하는 일
  - docs 폴더를 그대로 보여줌 → http://localhost:8000
  - POST /api/chat: 대화 모드의 LLM 호출 (API 키를 숨겨야 해서 서버에서만 함, chat.py)
  - 로컬 카메라 대체 모드 (아래)
  실행: set LOCAL_CAMERA=1 && venv\\Scripts\\python server.py

로컬 카메라 흐름 (LOCAL_CAMERA=1, WebSocket /ws)
  이 노트북은 Chrome 카메라 시작이 시간 초과(AbortError)돼서, 브라우저 카메라가 안 켜지면
  서버(파이썬)가 카메라를 직접 열고 JPEG 영상 + 관절을 보내고, 녹화가 끝나면 파이썬으로 인식함
  브라우저 → {"type": "start"} / {"type": "stop", "stage", "target"}
영상은 원본 방향으로 인식하고, 거울처럼 보여주는 건 페이지에서 그릴 때만 함
"""
import os, json, time, asyncio, threading
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, HTTPException, Body
from fastapi.staticfiles import StaticFiles

import chat

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_CAMERA = os.environ.get('LOCAL_CAMERA') == '1'

app = FastAPI()


@app.get('/api/config')
def config():
    return {'localCamera': LOCAL_CAMERA}


@app.post('/api/chat')
async def chat_api(body: dict = Body(...)):
    """대화 모드: 단어별 인식 후보 + 지난 대화 → LLM 대답. API 키는 서버(.env)에만 있음"""
    role, history, words = body.get('role'), body.get('history'), body.get('words')
    vocab = body.get('vocab') or []                               # 상황별 대화에서 배운 단어 (자유 대화는 빈 목록)
    ok = (isinstance(role, str) and 0 < len(role) <= 60
          and isinstance(vocab, list) and len(vocab) <= 40
          and all(isinstance(v, str) and len(v) <= 20 for v in vocab)
          and isinstance(history, list) and len(history) <= 20
          and all(isinstance(m, dict) and m.get('role') in ('user', 'assistant')
                  and isinstance(m.get('text'), str) and len(m['text']) <= 300 for m in history)
          and isinstance(words, list) and 0 < len(words) <= 10
          and all(isinstance(c, list) and 0 < len(c) <= 5 for c in words)
          and all(isinstance(x, dict) and isinstance(x.get('word'), str) and len(x['word']) <= 20
                  and isinstance(x.get('p'), (int, float)) for c in words for x in c))
    if not ok:
        raise HTTPException(400, '대화 내용 모양이 잘못됐어요')
    try:
        return await asyncio.to_thread(chat.reply, role, history, words, vocab)
    except RuntimeError as e:                                     # 키가 없을 때
        raise HTTPException(503, str(e))
    except Exception as e:                                        # OpenAI 오류 (키 틀림, 한도 초과 등)
        raise HTTPException(502, f'LLM 응답을 받지 못했어요 ({type(e).__name__})')


# ---------------- 로컬 카메라 모드 (LOCAL_CAMERA=1일 때만) ----------------
if LOCAL_CAMERA:
    import cv2
    import keras
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from keypoints import to_openpose, to_sequence, top_k, show, quality_warnings, STAGES

    MODEL_DIR = os.path.join(HERE, 'model')
    REC_DIR = os.path.join(HERE, 'recordings')
    MP_TASK = os.path.join(MODEL_DIR, 'holistic_landmarker.task')
    MIN_FRAMES = 15
    STAGE_NAMES = list(STAGES)
    model = keras.models.load_model(os.path.join(MODEL_DIR, 'fonly_model.keras'))
    with open(os.path.join(MODEL_DIR, 'fonly_label2id.json'), encoding='utf-8') as f:
        id2label = {i: w for w, i in json.load(f).items()}
    active = None                                                 # 지금 카메라를 쓰는 연결

    def recognize(frames, stage):
        """stage가 있으면 그 단계 단어 안에서(학습), None이면 3,086개 전체에서(대화) 고름"""
        seq = to_sequence(frames)
        probs = model.predict(seq[None], verbose=0)[0]
        cands = STAGES[STAGE_NAMES[stage]] if stage is not None else None
        res = top_k(probs, id2label, 5, cands)
        return seq, res, quality_warnings(frames, res[0][1])

    def save_recording(frames, seq, res, seconds, stage, target):
        """나중에 정확도 분석용. 영상은 없고 관절 좌표만 저장"""
        os.makedirs(REC_DIR, exist_ok=True)
        name = time.strftime('%Y%m%d_%H%M%S')
        np.savez_compressed(os.path.join(REC_DIR, f'{name}.npz'), raw=np.stack(frames), seq=seq,
                            mirror_input=False, swap_hands=False, top5=np.array([w for w, _ in res]),
                            fps=len(frames) / max(seconds, 1e-6), seconds=seconds,
                            stage=-1 if stage is None else stage, target=target or '')

    def result_reply(frames, stage, target, seconds):
        """관절 프레임들 → 페이지에 보낼 결과"""
        if len(frames) < MIN_FRAMES:
            return {'type': 'result', 'short': True, 'frames': len(frames)}
        seq, res, warns = recognize(frames, stage)
        save_recording(frames, seq, res, seconds, stage, target)
        return {'type': 'result', 'short': False, 'frames': len(frames), 'seconds': round(seconds, 2),
                'warnings': warns, 'top': [{'word': w, 'label': show(w), 'p': round(p, 4)} for w, p in res]}

    def new_landmarker():
        opts = vision.HolisticLandmarkerOptions(base_options=BaseOptions(model_asset_path=MP_TASK),
                                                running_mode=vision.RunningMode.VIDEO,
                                                min_hand_landmarks_confidence=0.3)
        return vision.HolisticLandmarker.create_from_options(opts)

    class Camera:
        """카메라를 따로 계속 읽어서 항상 최신 장면만 들고 있음. 처리가 밀려도 옛날 장면이 쌓이지 않음"""

        def __init__(self):
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.frame, self.number, self.failed, self.running = None, 0, False, True
            self.thread = threading.Thread(target=self._read, daemon=True)
            self.thread.start()

        def _read(self):
            while self.running:
                ok, img = self.cap.read()
                if not ok:
                    self.failed = True
                    return
                self.frame = img                                  # 참조 교체 한 번이라 잠금 없이도 안전
                self.number += 1

        def close(self):
            self.running = False
            self.thread.join(timeout=2)
            self.cap.release()

    def encode(img):
        """화면에 보여줄 JPEG"""
        h, w = img.shape[:2]
        small = cv2.resize(img, (800, round(800 * h / w)), interpolation=cv2.INTER_NEAREST)
        return cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()

    def detect(landmarker, img, ts):
        """카메라 장면 → (50, 3) 관절"""
        h, w = img.shape[:2]
        rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return to_openpose(landmarker.detect_for_video(rgb, ts), w, h), w, h

    @app.websocket('/ws')
    async def ws_endpoint(ws: WebSocket):
        global active
        await ws.accept()
        # 카메라는 한 곳만 열 수 있어서, 새 탭이 들어오면 이전 연결을 끝내고 이어받음
        if active:
            previous, active = active, None
            await previous['ws'].close()
            await previous['done'].wait()
        me = active = {'ws': ws, 'done': asyncio.Event()}
        landmarker = await asyncio.to_thread(new_landmarker)
        cam = await asyncio.to_thread(Camera)
        send_lock = asyncio.Lock()                                # 영상과 결과가 동시에 나가지 않게
        st = {'run': True, 'recording': False, 'frames': [], 't_start': 0.0}

        async def next_frame(seen):
            """seen 다음의 새 장면을 기다림. 카메라가 끊기면 None"""
            while st['run'] and not cam.failed:
                if cam.number != seen:
                    return cam.number, cam.frame
                await asyncio.sleep(0.004)
            return None, None

        async def send_video():
            """관절 찾기를 기다리지 않고 영상부터 바로 보냄"""
            seen = 0
            while st['run']:
                seen, img = await next_frame(seen)
                if img is None:
                    break
                jpeg = await asyncio.to_thread(encode, img)
                async with send_lock:
                    await ws.send_bytes(jpeg)
            if cam.failed:
                async with send_lock:
                    await ws.send_json({'type': 'camera-error'})

        async def find_points():
            """최신 장면만 골라 관절을 찾음. 녹화 중이면 프레임으로 모음"""
            seen, last_ts = 0, 0
            while st['run']:
                seen, img = await next_frame(seen)
                if img is None:
                    break
                last_ts = max(int(time.monotonic() * 1000), last_ts + 1)
                pts, w, h = await asyncio.to_thread(detect, landmarker, img, last_ts)
                if st['recording']:
                    st['frames'].append(pts)
                async with send_lock:
                    await ws.send_json({'type': 'points', 'count': len(st['frames']),
                                        'pts': [[round(float(x) / w, 4), round(float(y) / h, 4), bool(c > 0)]
                                                for x, y, c in pts]})

        tasks = [asyncio.create_task(send_video()), asyncio.create_task(find_points())]
        try:
            while True:
                msg = await ws.receive()
                if msg['type'] == 'websocket.disconnect':
                    break
                data = json.loads(msg['text'])
                if data['type'] == 'start':
                    st.update(recording=True, frames=[], t_start=time.time())
                elif data['type'] == 'stop':
                    st['recording'] = False
                    reply = await asyncio.to_thread(result_reply, st['frames'], data.get('stage'),
                                                    data.get('target'), time.time() - st['t_start'])
                    async with send_lock:
                        await ws.send_json(reply)
        finally:
            st['run'] = False
            await asyncio.gather(*tasks, return_exceptions=True)  # 카메라를 놓기 전에 두 작업이 끝나길 기다림
            await asyncio.to_thread(cam.close)
            landmarker.close()
            if active is me:
                active = None
            me['done'].set()


# 화면(docs 폴더)은 맨 마지막에 붙여야 /ws, /api 주소를 가로채지 않음
app.mount('/', StaticFiles(directory=os.path.join(HERE, 'docs'), html=True), name='site')

if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)

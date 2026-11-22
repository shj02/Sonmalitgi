"""수어 사전 영상 주소 모으기 (한국수어누리사전, 한국수어사전 둘 다)

ksl_links.txt (프로젝트 폴더)에 한 줄에 하나씩 "단어 링크" 또는 "단어 번호"를 적고 실행
  안녕하세요 https://ksldict.korean.go.kr/kslserv/sign/signWord.do?signWordId=1802&from=search
  커피 1234                     (번호만 쓰면 누리사전 번호)
  이름 https://sldict.korean.go.kr/front/sign/signContentsView.do?origin_no=7059&top_category=CTE&...
실행: venv\\Scripts\\python tools\\fetch_ksl.py  →  docs/model/ksl_videos.json

영상은 사전 서버의 파일을 그대로 재생만 함 (복사·편집하지 않음)
  누리사전: 공공누리 제4유형 / 한국수어사전: CC BY-NC-ND  (둘 다 출처 표시, 비영리, 변경 금지)
"""
import os, re, sys, json, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from keypoints import DISPLAY

# 링크 파일에는 화면 이름(감사하다, 미안하다 등)을 써도 됨 → 모델 단어 이름(감사합니다 등)으로 바꿔서 저장
TO_WORD = {part.strip(): word for word, label in DISPLAY.items() for part in re.split(r'[,/·]', label) + [label]}
SRC = os.path.join(ROOT, 'ksl_links.txt')
OUT = os.path.join(ROOT, 'docs', 'model', 'ksl_videos.json')
BASE = 'https://ksldict.korean.go.kr/kslserv'


def word_id(text):
    m = re.search(r'signWordId=(\d+)', text) or re.fullmatch(r'\s*(\d+)\s*', text)
    return int(m.group(1)) if m else None


def fetch(sign_id):
    url = f'{BASE}/swd/getSignWordDetail.do?signWordId={sign_id}&clickFrom=search'
    with urllib.request.urlopen(url, timeout=20) as r:
        view = json.load(r)['signWordView']
    video = view.get('signMainVideo') or {}
    if not video.get('filePath'):
        raise ValueError('영상이 없어요')
    return {'id': sign_id, 'video': BASE + video['filePath'], 'thumb': BASE + video.get('fileThumbnailPath', ''),
            'title': ', '.join(view.get('corExprsCnArr') or []) or view.get('corExprsCn') or ''}


SL = 'https://sldict.korean.go.kr'


def sl_ids(text):
    """한국수어사전 링크 → (origin_no, top_category)"""
    m = re.search(r'origin_no=(\d+)', text)
    if not m:
        return None
    c = re.search(r'top_category=(\w+)', text)
    return int(m.group(1)), (c.group(1) if c else 'CTE')


def exists(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Range': 'bytes=0-0'})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status in (200, 206)
    except Exception:
        return False


def fetch_sl(origin_no, cat):
    """한국수어사전: 단어 화면이 영상 칸을 불러올 때 쓰는 주소에 물어봄. 페이지(https)에서 막히지 않게 https로 바꿈"""
    data = f'origin_no={origin_no}&top_category={cat}&speed=one'.encode()
    req = urllib.request.Request(f'{SL}/front/sign/include/controlVideoSpeed.do', data=data, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=20) as r:
        html = r.read().decode('utf-8', 'ignore')
    m = re.search(r'src="([^"]+_320X240\.mp4)"', html)
    if not m:
        raise ValueError('영상이 없어요')
    small = m.group(1).replace('http://', 'https://')
    big = small.replace('_320X240.mp4', '_700X466.mp4')               # 더 큰 영상이 있으면 그걸 씀
    video = big if exists(big) else small
    return {'src': 'sldict', 'id': origin_no, 'video': video,
            'thumb': '',                                          # 큰 미리보기 그림이 없음 (영상이 바로 재생돼서 괜찮음)
            'page': f'{SL}/front/sign/signContentsView.do?origin_no={origin_no}&top_category={cat}', 'title': ''}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    result = {}
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            result = json.load(f)
    with open(SRC, encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]
    for line in lines:
        name, _, rest = line.partition(' ')
        word = TO_WORD.get(name, name)
        sl = sl_ids(rest)
        if sl:                                                    # 한국수어사전 링크
            if result.get(word, {}).get('src') == 'sldict' and result[word]['id'] == sl[0]:
                continue
            try:
                result[word] = fetch_sl(*sl)
                print(f"{word} → 한국수어사전 {sl[0]}")
            except Exception as e:
                print(f'실패: {word} 한국수어사전 {sl[0]} ({e})')
            time.sleep(0.3)
            continue
        sign_id = word_id(rest)
        if sign_id is None:
            print(f'건너뜀 (번호를 못 찾음): {line}')
            continue
        if result.get(word, {}).get('id') == sign_id and result[word].get('src', 'ksl') == 'ksl':
            continue                                              # 이미 받은 단어는 다시 안 물어봄
        try:
            result[word] = fetch(sign_id)
            print(f"{word} → {sign_id} ({result[word]['title']})")
        except Exception as e:
            print(f'실패: {word} {sign_id} ({e})')
        time.sleep(0.3)                                           # 사전 서버에 부담 안 주게 천천히
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f'영상 {len(result)}개 저장 → {OUT}')


if __name__ == '__main__':
    main()

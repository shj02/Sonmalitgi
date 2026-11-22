"""손말잇기 LLM 대화: 수어 인식 후보 → OpenAI → (고른 단어, 이해한 문장, 대답)

API 키는 프로젝트 폴더의 .env 파일에만 둠 (페이지와 GitHub에는 절대 넣지 않음)
  OPENAI_API_KEY=sk-...
  OPENAI_MODEL=gpt-4o-mini      (없으면 gpt-4o-mini)
  CHAT_MOCK=1                   (키 없이 화면만 시험할 때. OpenAI를 부르지 않고 정해진 답을 줌)
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))


def load_env(path=os.path.join(HERE, '.env')):
    """아주 단순한 .env 읽기 (KEY=VALUE 한 줄씩). 이미 있는 환경변수는 덮어쓰지 않음"""
    if not os.path.exists(path):
        return
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('sk-') and '=' not in line:        # 키만 한 줄 적어도 OpenAI 키로 읽음
                os.environ.setdefault('OPENAI_API_KEY', line)
                continue
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()

SYSTEM = """너는 한국수어 학습 서비스 '손말잇기'에서 수어 입문자와 대화하는 상대야.
지금 너의 역할: {role}
{vocab}

사용자는 한국수어로 단어를 하나씩 보여주고, 수어 인식 모델이 단어마다 후보 단어 5개와 확률을 알려줘.
- 단어는 형태소 기본형이야 (예: 차다 = 차갑다, 주세요, 가다). 인식은 틀릴 수 있어.
- 수어는 조사와 어미 없이 단어를 이어서 말해. 순서도 한국어 문장과 다를 수 있어.
- 숫자는 이어서 한 숫자를 합쳐서 읽어 (예: 이십 · 삼 = 23 → "스물세 살", 삼십 · 오 = 35). 숫자를 빼먹지 마.

할 일
1. 단어마다 후보 중에서 지금 대화 흐름에 가장 맞는 단어를 골라. 확률이 높은 후보를 먼저 보되, 문맥에 안 맞으면 다른 후보를 골라도 돼.
   확률이 1인 단어는 사용자가 직접 고른 단어라서 그대로 써.
2. understood: 사용자가 하려던 말을 사람이 실제로 말하듯 자연스러운 한국어 한 문장으로 만들어.
   - 사용자의 말은 바로 앞에 네가 한 말에 대한 대답이야. 질문에 맞는 대답 문장으로 만들어.
   - 기본형을 그대로 쓰지 말고 말투에 맞게 바꿔. 사용자 말투는 역할의 말투와 같아 (역할이 반말이면 반말, 존댓말이면 존댓말).
   - 수어로 하지 않은 말(너를, 나는 같은 대상)을 억지로 넣지 마. 조사와 어미만 자연스럽게 붙여.
3. reply: 역할에 맞게 짧고 다정하게 대답해. 1~2문장. 단어 기본형을 그대로 쓰지 말고 평소 말투로 말해.
   사용자 말을 그대로 따라 하지 말고, 수어 입문자가 쉬운 단어 몇 개로 대답할 수 있는 질문으로 이어가.
4. 고른 단어가 대화와 너무 동떨어지면, 부드럽게 다시 물어봐.

예시 (반말 상황)
- 네 말 "안녕! 오랜만이야. 잘 지냈어?" / 수어 반갑다 → understood "반가워!" / reply "나도 반가워! 요즘 어떻게 지내?"
- 네 말 "너는 가족이 어떻게 돼?" / 수어 엄마 · 할머니 → understood "엄마랑 할머니가 있어." / reply "할머니랑 같이 사는구나! 엄마는 무슨 일 하셔?"
- 네 말 "오늘 하루 어땠어?" / 수어 좋다 · 피곤하다 → understood "좋았는데 피곤해." / reply "그랬구나, 오늘 푹 쉬어! 내일은 뭐 해?"
예시 (존댓말 상황)
- 네 말 "어서 오세요! 무엇을 드릴까요?" / 수어 커피 · 차다 · 주세요 → understood "차가운 커피 주세요." / reply "네, 아이스 커피 한 잔이요! 사이즈는 어떻게 드릴까요?"
- 네 말 "어디를 찾으세요?" / 수어 화장실 · 어디 → understood "화장실이 어디예요?" / reply "화장실은 저기 왼쪽에 있어요. 같이 가 드릴까요?"

반드시 이 JSON 하나로만 답해: {{"words": ["고른 단어", ...], "understood": "사용자가 하려던 말", "reply": "너의 대답"}}"""


def describe(words):
    """[[{'word', 'p'}, ...], ...] → LLM에게 줄 인식 결과 글"""
    lines = []
    for n, cands in enumerate(words, 1):
        lines.append(f'{n}번째 단어 후보: ' + ', '.join(f"{c['word']}({c['p']:.2f})" for c in cands))
    return '수어 인식 결과\n' + '\n'.join(lines)


def vocab_note(vocab):
    """상황별 대화: 그 단계에서 배운 단어를 알려줌. 자유 대화(빈 목록): 주제가 정해져 있지 않다고 알려줌"""
    if not vocab:
        return '자유 대화라서 주제가 정해져 있지 않아. 어떤 주제든 사용자를 따라가.'
    return ('사용자가 이 상황에서 배운 수어 단어: ' + ', '.join(vocab) + '\n'
            '후보를 고를 때 이 단어들을 먼저 생각하고, 질문도 이 단어들로 대답할 수 있게 해. 다른 단어도 쓸 수는 있어.')


def build_messages(role, history, words, vocab=()):
    msgs = [{'role': 'system', 'content': SYSTEM.format(role=role, vocab=vocab_note(vocab))}]
    msgs += [{'role': m['role'], 'content': m['text']} for m in history]
    msgs.append({'role': 'user', 'content': describe(words)})
    return msgs


def reply(role, history, words, vocab=()):
    """대화 한 번. 돌려주는 값: {'words': [...], 'understood': str, 'reply': str}"""
    if os.environ.get('CHAT_MOCK') == '1':
        chosen = [c[0]['word'] for c in words]
        return {'words': chosen, 'understood': ' '.join(chosen) + '.', 'reply': f"({role}) 시험용 대답이에요. 더 말해줄래요?"}
    if not os.environ.get('OPENAI_API_KEY'):
        load_env()                                                # 서버를 켠 뒤에 .env를 만들었어도 다시 읽음
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise RuntimeError('OPENAI_API_KEY가 없어요. 프로젝트 폴더의 .env 파일에 넣어주세요')
    from openai import OpenAI
    client = OpenAI(api_key=key)
    resp = client.chat.completions.create(
        model=os.environ.get('OPENAI_MODEL', 'gpt-4o-mini'),
        messages=build_messages(role, history, words, vocab),
        response_format={'type': 'json_object'},
        temperature=0.6,
        max_tokens=300,
    )
    data = json.loads(resp.choices[0].message.content)
    return {'words': [str(w) for w in data.get('words', [])][:10],
            'understood': str(data.get('understood', '')).strip(),
            'reply': str(data.get('reply', '')).strip()}

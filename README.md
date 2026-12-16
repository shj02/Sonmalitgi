# 🤟 손말잇기 (Sonmal-itgi) - AI 기반 수어 학습 및 AI 대화 웹 서비스

<img width="1920" height="1080" alt="표지" src="https://github.com/user-attachments/assets/c86be9fd-f230-48d3-b842-67f7853f7e42" />

> **웹캠과 인터넷만 있다면 언제 어디서든 누구나 수어를 학습할 수 있게**  
> '손으로 이어가는 말'이라는 의미의 **손말잇기**는 웹캠으로 수어 동작을 인식해 정답 피드백을 주고, 배운 단어로 AI와 대화까지 이어갈 수 있는 수어 학습 웹 서비스입니다.

🔗 **데모**: https://shj02.github.io/Sonmalitgi/

<img width="1600" height="900" alt="01_goal" src="https://github.com/user-attachments/assets/fe0ea84d-1ed3-4b54-8fae-c5db5c8c9377" />

---

## 📌 1. 프로젝트 개요 (Project Overview)

수어는 청각장애인의 중요한 언어적 수단이지만, **수어를 처음 배우는 청각장애인**이나 **수어를 새로 배우려는 일반인** 모두 초기 습득 과정에서 올바른 동작 피드백을 받기 어렵다는 한계가 있습니다. 또한 독학 환경에서는 학습한 수어를 바로 써 볼 실전 소통 기회가 부족합니다.

**손말잇기**는 웹캠으로 사용자의 수어 동작을 인식해 **바로 정답 피드백**을 주고, **LLM(대형 언어 모델) 기반 대화**로 배운 단어를 실제 대화에 써 볼 수 있게 돕는 통합 웹 서비스입니다.

### 👥 주요 타겟 사용자 (Target Audience)
- **수어 입문 청각장애인**: 수어를 처음 접하거나 체계적인 기초 수어 습득과 피드백이 필요한 사용자
- **수어 학습 일반인**: 청각장애인과의 소통, 봉사, 교양 등의 목적으로 수어를 배우려는 사용자

### 🧭 서비스 한눈에 보기
- **학습**: 사전 영상을 보고 따라 하면 바로 정답 피드백
- **대화**: 수어로 말하면 AI가 대답하는 대화 연습
- **기록**: 단계별 진도, 단어별 정답률, 복습이 필요한 단어 확인

<img width="1600" height="900" alt="02_service_overview" src="https://github.com/user-attachments/assets/5603f318-c68f-48f1-8a00-66277647e477" />

---

## ✨ 2. 주요 기능 (Key Features)

### 🎯 1. 수어 학습 [시연영상🔗](https://youtu.be/8uV-ENjebZU)
- **6단계 커리큘럼**: 인사·안부 → 자기소개 → 감정·일상 → 가족·사람 → 카페·음식 → 장소·교통
- **사전 영상 보고 따라 하기**: 국립국어원 한국수어사전의 시범 영상을 보고 웹캠 앞에서 동작을 따라 합니다.
- **웹캠 수어 인식 + 정답 피드백**: 녹화한 동작을 인식해, 지금 배우는 단계의 단어 안에서 정답 여부를 알려줍니다.

<img width="1600" height="900" alt="07_screen_learning" src="https://github.com/user-attachments/assets/94a6ec16-4db4-47d5-9bed-0b3f21e7fee2" />

<img width="1920" height="1080" alt="사이드바" src="https://github.com/user-attachments/assets/d6fc1f7a-93db-4e8a-81ad-ef074061d2d6" />

### 💬 2. 수어 대화 (AI 대화) [시연영상🔗](https://youtu.be/bVbH7-wgBq8)
- **주제 대화**: 1~6단계 학습 주제에 맞춘 상황 대화 (예: 카페 주문)
- **자유 대화**: 주제 없이 배운 단어로 자유롭게 대화, AI가 계속해서 질문하여 대화가 끊기지 않게 프롬프트 설계
- **수어 ➔ 문장**: 인식된 상위 후보 단어 중에서 고르면, LLM이 단어를 문장으로 이해하고 상황에 맞게 대답합니다.
- **모르는 단어 찾아보기**: 한국수어사전·한국수어누리사전으로 바로 연결

<img width="1600" height="900" alt="08_screen_chat" src="https://github.com/user-attachments/assets/4c3274e5-12e5-4edc-af28-8c58b6c233f8" />

### 📒 3. 학습 기록
- **성취도**: 단계별 진도, 학습한 단어 수, 연습 횟수, 복습이 필요한 단어
- **단어장**: 학습한 단어 / 복습할 단어 / 학습 전 단어로 나눠 보기, 단어별 연습·정답 횟수와 정답률, 사전 영상 다시 보기
- **기록 저장**: 구글 로그인 시 계정별로 저장(Firebase), 로그인하지 않아도 이 기기에 저장

<img width="1600" height="900" alt="09_screen_record_progress" src="https://github.com/user-attachments/assets/54adc7a0-efad-484c-9d9d-be943de6c242" />

<img width="1600" height="900" alt="10_screen_record_wordbook" src="https://github.com/user-attachments/assets/ceb92b3d-6867-4ba7-8e8f-45a83dfd2918" />

### 🖥️ 화면 구성
- **사이드바**: 학습 / 대화 / 기록 / 사전 / 설정 메뉴
- **안내 대화창**: 지금 배울 수어와 진행 안내를 말풍선으로 보여줌
- **카메라 영역**: 웹캠 화면과 녹화 시작 버튼
- **피드백 영역**: 소리 파동 모양의 원으로 인식 상태를 보여줌
- **학습 카드**: 지금 배우는 단어와 시범 영상 (대화 화면에서는 대화 입력창)

---

## 🏗️ 3. 시스템 구조 (System Architecture)

### 🔄 구현 프로세스
인식 과정은 **모두 사용자 기기의 브라우저 안에서** 이루어집니다. 웹캠 영상은 서버로 보내지 않습니다.

1. **웹캠 입력**: 브라우저에서 카메라 영상 받기
2. **관절 추출**: MediaPipe Holistic으로 몸 8점 + 양손 42점 = 관절 50개 추출 (사전학습 모델, Google)
3. **전처리**: 목 기준·어깨너비로 좌표 정규화, 인식 안 된 손 보간
4. **구간 나누기**: 손을 내린 구간을 기준으로 단어를 나누고 60프레임으로 맞춤
5. **수어 인식**: 직접 학습한 LSTM 모델이 3,086개 단어 중 상위 5개 후보 출력
6. **결과·피드백**: 학습은 정답 피드백, 대화는 후보 선택, 기록은 Firebase 저장
7. **AI 대화** (서버): 인식된 단어를 OpenAI GPT가 문장으로 이해하고 상황에 맞게 대답

<img width="1600" height="900" alt="05_pipeline" src="https://github.com/user-attachments/assets/f40fc7df-c6c9-4a98-a520-cbabaa8113fa" />

### 🧩 서비스 구조
- **모델 학습 (개발 단계)**: AI Hub 수어 영상 → AWS EC2에서 관절 추출·학습 데이터 생성 → LSTM 학습 → 웹용 모델로 변환해 배포
- **사용자 브라우저 (GitHub Pages 배포)**: 웹캠, MediaPipe Holistic + LSTM 인식, 화면(HTML/JavaScript), 브라우저 저장소
- **Firebase**: Authentication(구글 로그인), Firestore(계정별 학습 기록)
- **LLM 서버 (배포 예정)**: API 키를 숨기고 대화 요청을 OpenAI GPT에 전달하는 Python 서버
- **국립국어원 수어 사전**: 한국수어사전·한국수어누리사전의 시범 영상을 그대로 재생 (복사·편집하지 않음)

<img width="1600" height="900" alt="06_architecture" src="https://github.com/user-attachments/assets/49fe8ac4-5320-4fba-91e7-bbb9f5c58cb2" />

---

## 🛠️ 4. 기술 스택 (Tech Stack)

- **AI · 모델**
  - Python, TensorFlow · Keras (LSTM 수어 인식 모델)
  - MediaPipe Holistic (관절 추출)
  - OpenAI GPT (gpt-4o-mini, 대화 생성)
- **데이터 · 학습 환경**
  - AI Hub 수어 영상 데이터, NumPy
  - AWS EC2
- **웹 · 서버**
  - HTML, CSS, JavaScript
  - FastAPI (LLM 대화 중계 서버, 배포 예정)
- **배포 · 개발 도구**
  - Firebase (Authentication, Firestore)
  - GitHub, GitHub Pages
  - Claude Code

---

## 📊 5. 데이터셋 및 성능 (Dataset & Performance)

### 데이터셋
- **AI Hub 수어 영상**: 16명 · 정면 영상 · 단어 48,000개 + 문장 32,000개 = 총 80,000개
- **학습 데이터**
  - 16명 중 10명
  - 수어 단어 **3,086개** 학습 (단어당 30개씩, 총 **92,580개** 샘플)
  - 단어 영상 + 문장 영상에서 잘라낸 단어를 함께 사용
  - 영상마다 **관절 50개(몸 8, 양손 42)** 를 **60프레임**으로 추출
- **검증 · 테스트 데이터**
  - 학습에 쓰지 않은 6명 (검증 3명 / 테스트 3명)
  - 직접 촬영한 웹캠 녹화 92개로 실사용 테스트
  - 2단어 연속 동작으로 문장 인식 테스트

<img width="1600" height="900" alt="03_dataset" src="https://github.com/user-attachments/assets/35858da4-cdfd-42f6-8de6-9b3a38f5c78b" />

### 성능 측정
- **모델 성능**
  - **Top 1 정확도 80%**: 3,086개 단어 중 1순위가 정답
  - **Top 5 정확도 94%**: 상위 5개 후보 안에 정답이 포함
  - **단계 안 정확도 92%**: 학습 단계의 단어 안에서 판단
- **서비스 성능**
  - **웹캠 정답률 90%**: 직접 녹화한 웹캠 영상, 학습 단계 단어 기준
  - **연속 2단어 인식 72%**: 두 단어 모두 상위 5개 후보 안에 포함

<img width="1600" height="900" alt="04_performance" src="https://github.com/user-attachments/assets/5df12d6d-d481-47ee-a9e7-6183e264f3e3" />

---

## 🌱 6. 기대 효과 (Expected Effects)

- **사용자 측면**
  - 웹캠만 있으면 시간·장소 제약 없이 누구나 학습 가능
  - AI가 실시간으로 동작을 인식·교정해 혼자서도 학습 가능
  - 청각장애인·비장애인 모두 하나의 플랫폼에서 학습
- **사회적 측면**
  - 지역과 상관없이 동일한 품질의 콘텐츠 제공 → 지역 격차 해소
  - 수어 통역사 의존도 완화, 일상 접점에서 직접 소통 가능
  - 수어 학습 진입 장벽을 낮춰 저변 확대에 기여

---

## 📄 7. 라이선스 및 출처 (License & Credits)

- 이 프로젝트의 **소스 코드**는 MIT License를 따릅니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참고하세요.
- **수어 영상 데이터**: [AI Hub](https://www.aihub.or.kr) 수어 영상 데이터로 모델을 학습했으며, 원본 데이터는 이 저장소에 포함되어 있지 않습니다. 데이터 이용은 AI Hub 이용 약관을 따릅니다.
- **수어 시범 영상**: 국립국어원 [한국수어사전](https://sldict.korean.go.kr)의 영상을 그대로 재생하며(복사·편집하지 않음), 해당 영상의 저작권은 국립국어원에 있습니다. (출처: 국립국어원 한국수어사전, CC BY-NC-ND)

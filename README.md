# 🤟 손말잇기 (Sonmal-itgi) - AI 기반 사용자 맞춤형 수어 학습 및 실시간 소통 시뮬레이션 웹 플랫폼

> **수어 초심자(청각장애인 & 일반인)를 위한 AI 수어 동작 교정 및 LLM 기반 인터랙티브 소통 웹 서비스**  
> '손으로 이어가는 말'이라는 의미의 **손말잇기**는 카메라 기반 실시간 손동작 인식·피드백 시스템과 LLM 대화 인터랙션을 결합하여 수어 습득 진입장벽을 허물고 매끄러운 소통 경험을 제공합니다.

---

## 📌 1. 프로젝트 개요 (Project Overview)

수어는 청각장애인의 중요한 언어적 수단이지만, 선천적·후천적 이유로 **수어를 처음 배우는 청각장애인**이나 **수어를 새로 배우려는 일반인** 모두 초기 습득 과정에서 올바른 동작 피드백을 받기 어렵다는 한계가 있습니다. 또한 독학 환경에서는 학습한 수어를 즉시 활용해 볼 실전 소통 기회가 부족합니다.

**손말잇기**는 사용자의 손동작 키포인트를 실시간으로 추적·분석하여 **올바른 수어 동작을 교정**해 주고, **LLM 기반 대화 시뮬레이션**을 통해 AI와 실시간 수어로 대화하며 수어 습득 및 소통 역량을 키울 수 있도록 돕는 통합 웹 서비스입니다.

### 👥 주요 타겟 사용자 (Target Audience)
- **수어 입문 청각장애인**: 수어를 처음 접하거나 체계적인 지화 및 기초 수어 습득과 피드백이 필요한 청각장애인 유저
- **수어 학습 일반인**: 청각장애인과의 소통, 봉사, 교양 등의 목적으로 수어를 배우고자 하는 일반인 유저

---

## ✨ 2. 주요 기능 (Key Features)

### 🎯 1. 실시간 수어 동작 학습 및 교정 (Real-time Gesture Learning & Correction)
- **3분할 화면 레이아웃**: `[실시간 캠 (Live Cam) | 표준 동작 가이드 (Standard Guide) | AI 피드백 (AI Feedback)]`
- **실시간 키포인트 트래킹**: MediaPipe를 활용해 유저 손가락 관절 21개 좌표 및 몸짓 랜드마크 실시간 추적 및 시각화
- **정밀 동작 교정 피드백**: AI Hub 데이터셋에서 추출한 표준 좌표(Baseline)와 유저 관절 좌표를 비교하여, **AI 피드백 영역**에 실시간 교정 코멘트 텍스트 및 음파 비주얼라이저 반응 출력
- **단계별 커리큘럼**: 지화(자음/모음), 기초 단어 등 입문자를 위한 체계적 학습 구성

### 💬 2. LLM 기반 수어 소통 시뮬레이션 (LLM-based Sign Communication Simulation)
- **3분할 화면 레이아웃**: `[실시간 캠 (Live Cam) | 대화 채팅창 (Chat) | Visual AI (Audio Visualizer)]`
- **수어 ➔ 텍스트 자동 번역**: 연속 손동작을 인식하여 대화 채팅창 내 텍스트 메시지로 실시간 변환 및 입력
- **LLM 기반 인터랙티브 대화**: Google Gemini API를 연동하여 입력된 수어 텍스트에 맞춘 자연스러운 답변 생성 및 실시간 대화 유전
- **AI 튜터링 피드백**: 문맥에 맞지 않거나 오용된 수어 표현 감지 시 LLM 튜터가 맞춤 교정 팁 제시

---

## 🏗️ 3. 시스템 아키텍처 (System Architecture)

**손말잇기** 서비스는 프론트엔드와 백엔드가 실시간 통신 파이프라인으로 연결되어 유저의 손동작을 실시간으로 추적하고 LLM 대화로 연결하는 구조를 갖습니다.

### 1️⃣ Frontend Layer (사용자 인터페이스)
* **웹캠 비디오 스트림**: 사용자 카메라를 통해 실시간 손동작 프레임 캡처
* **3분할 실시간 UI 대시보드**:
  * **학습 파트**: [실시간 캠 | 표준 동작 가이드 | AI 피드백]
  * **대화 파트**: [실시간 캠 | 대화 채팅창 | Visual AI]

### 2️⃣ Communication Bridge (통신 계층)
* **WebSocket / REST API**: 카메라 프레임 좌표 데이터 및 실시간 대화 메세지 양방향 전송

### 3️⃣ Backend AI Pipeline (FastAPI 서버 엔진)
* **Vision Pipeline (영상 처리)**: OpenCV 및 MediaPipe Hands를 활용해 21개 손가락 관절 키포인트 실시간 추출
* **Gesture Classifier (동작 분류)**: 추출된 랜드마크 시퀀스를 ST-GCN / LSTM 모델에 전달하여 수어 단어 및 문장 분류
* **LLM Engine (대화 및 교정)**: 인식된 수어 텍스트를 Google Gemini API에 전달하여 문맥에 맞는 자연스러운 답변 및 문법 교정 팁 생성

---

## 🛠️ 4. 기술 스택 (Tech Stack)

### Vision & AI Engine
- **Vision Pipeline**: OpenCV, MediaPipe Hands (웹캠 기반 21개 관절 키포인트 실시간 추출)
- **Gesture Classification**: PyTorch / TensorFlow, ST-GCN (Spatial-Temporal Graph Convolutional Networks), LSTM
- **LLM Engine**: Google Gemini API / OpenAI GPT-4o-mini (대화 생성 및 문법 교정)

### Backend & Frontend
- **Backend Framework**: Python FastAPI, Spring Boot
- **Real-Time Communication**: WebSockets, WebRTC
- **Frontend / UI**: React / Web Audio API (Audio Visualizer)
- **Database**: PostgreSQL / MySQL, Redis

---

## 📊 5. 활용 데이터셋 (Dataset)

- **AI Hub 한국수어 영상 데이터셋 (단일 메인 데이터셋)**
  - **수어 동작 분류 AI 모델 학습**: 한국 표준 수어 동작 영상을 활용하여 ST-GCN/LSTM 모델 학습
  - **실시간 동작 교정 정답 기준(Baseline) 구축**: AI Hub의 표준 영상에서 미리 추출한 **21개 관절 키포인트 좌표 데이터(JSON)**를 활용하여, 유저의 실시간 관절 좌표와 1:1 비교를 통한 정밀 교정 코멘트 출력에 활용

---

## 📅 6. 개발 로드맵 (Development Roadmap)

- **Phase 1 (1~4주차)**: 기획 확정, 개발 환경 구축, MediaPipe 기반 AI Hub 데이터 키포인트 전처리 파이프라인 구성
- **Phase 2 (5~8주차)**: ST-GCN/LSTM 기반 수어 동작 인식 모델 학습 및 분류 정확도 최적화
- **Phase 3 (9~11주차)**: FastAPI - WebSocket 기반 실시간 통신 파이프라인 구축 및 LLM 대화/교정 모듈 연동
- **Phase 4 (12~14주차)**: 3분할 학습/대화 UI 구현, Audio Visualizer 시각 연출 연동, 통합 테스트 및 시스템 배포

---

## 📄 7. 라이선스 (License)

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

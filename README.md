# fakeDetection-fastAPI

유튜브 영상 URL 하나로 **가짜뉴스(텍스트) / 딥보이스(음성) / 딥페이크(영상)** 여부를 동시에 분석하는 FastAPI 기반 탐지 서비스입니다.

## 파이프라인

1. YouTube URL 입력 → `yt-dlp`로 음원 다운로드 + 스트리밍 URL 추출
2. STT(Whisper)로 음성 → 텍스트 변환
3. 텍스트 감성분석 + Word2Vec 임베딩 → **자체 제작 LSTM 모델**로 가짜뉴스 여부 판별
4. 추출한 음원 → Wav2Vec2 기반 모델로 딥보이스(합성 음성) 여부 판별
5. 영상 프레임(얼굴 crop) → ViT 기반 모델로 딥페이크 영상 여부 판별
6. Gemini API로 내용 요약 후 관련 구글 뉴스 검색(팩트체크용 크로스체크)
7. 위 결과를 종합해 JSON으로 응답 (`GET /analysis`)

## 사용 모델

| 용도 | 모델 | 비고 |
|---|---|---|
| 가짜뉴스(텍스트) 판별 | LSTM (`best_model.keras`) | **자체 제작** — 직접 수집·구축한 가짜뉴스 데이터셋으로 학습한 커스텀 모델. Word2Vec 임베딩 + 문장 감성 점수를 입력으로 사용 |
| 문장 감성분석 | `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` | HuggingFace 사전학습 모델 |
| 단어 임베딩 | `GoogleNews-vectors-negative300` (Word2Vec) | Google 공개 사전학습 임베딩 |
| STT | `openai/whisper-base` | HuggingFace 사전학습 모델 |
| 딥보이스(음성) 판별 | `Wav2Vec2ForSequenceClassification` (`motheecreator/Deepfake-audio-detection` 기반) | 파인튜닝 체크포인트 |
| 딥페이크(영상) 판별 | `ViTForImageClassification` (`Hemg/AI-VS-REAL-IMAGE-DETECTION` 기반) | 파인튜닝 체크포인트(`best.pth`) |
| 요약 / 관련뉴스 검색 | Google Gemini (`gemini-1.5-flash`) | API 호출 |

> 이 프로젝트에서 직접 데이터를 수집하고 학습시킨 모델은 **가짜뉴스 판별용 LSTM 모델**입니다. 그 외 모델은 공개 사전학습 모델 또는 이를 파인튜닝한 체크포인트를 사용합니다.

## 폴더 구조

```
.
├── main.py, final.py, fakenews.py, deapvoice.py, deapFakeLive.py, module1.py   # 개발 초기 실험 스크립트
└── modules/                     # 배포용 FastAPI 패키지
    ├── main.py                  # FastAPI 앱 (GET /analysis)
    ├── Dockerfile
    ├── requirements.txt
    └── models/
        ├── config.json
        └── preprocessor_config.json
```

## 실행 방법

### 1. 모델 가중치 준비

용량 문제로 아래 파일들은 저장소에 포함되어 있지 않습니다. `modules/models/` 아래에 직접 배치해야 합니다.

- `GoogleNews-vectors-negative300.bin` — Word2Vec, Google 공개 배포본
- `best_model.keras` — 자체 학습한 가짜뉴스 판별 LSTM 모델
- `model.safetensors` — 딥보이스 판별 파인튜닝 가중치
- `best.pth` — 딥페이크 영상 판별 ViT 파인튜닝 체크포인트

### 2. API 키 준비

`modules/api_key.txt` 파일을 만들고 Google Generative AI(Gemini) API 키를 한 줄로 저장하세요. (`.gitignore`에 포함되어 저장소에는 올라가지 않습니다.)

### 3. 의존성 설치

```bash
pip install -r modules/requirements.txt
```

### 4. 서버 실행

```bash
cd modules
uvicorn main:app --host 0.0.0.0 --port 8000
```

또는 Docker로 실행:

```bash
cd modules
docker build -t fake-detection .
docker run -p 8000:8000 fake-detection
```

### 5. API 호출

```
GET /analysis?url=https://www.youtube.com/watch?v=...
```

응답 예시:

```json
{
  "title": "영상 제목",
  "content": "요약 내용",
  "fakeNewsRate": 0.0,
  "news": ["관련 뉴스 링크", "..."],
  "deepVoiceRate": 0.0,
  "deepFakeRate": 0.0
}
```

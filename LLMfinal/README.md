# 진료실에 가져가는 한 장

[웹 시연](https://clinic-visit-card-gxrykizwivvgnqfytwgrvf.streamlit.app/) · [최종 발표자료](./20243704_김서연_최종발표자료.pdf) · [실험 재현 안내](./experiments/README.md)

## 시연 화면

| 진료 준비 상담 | 진료 카드 |
| --- | --- |
| ![진료 준비 상담](docs/screenshots/consultation.png) | ![진료 카드](docs/screenshots/card.png) |
| **인쇄용 진료 카드** | **문서 설명과 다음 진료 질문** |
| ![인쇄용 진료 카드](docs/screenshots/print.png) | ![문서 설명과 다음 진료 질문](docs/screenshots/document.png) |

## 프로젝트 소개

진료 전에는 증상과 궁금한 점을 한 장의 카드로 정리하고, 진료 후에는 안내문을 읽고 다음에 의료진에게 물어볼 질문을 준비하는 서비스입니다. 상담과 문서에서 확인할 수 있는 정보를 중심으로 진료 준비를 돕습니다.

## 주요 기능

- **진료 준비 상담**으로 증상을 입력하거나 ChatGPT 공유 대화를 가져옵니다.
- **진료 카드**에서 증상 메모와 질문을 수정하고, 인쇄용 HTML로 내보냅니다.
- **문서 분석**에서 안내문 사진을 OCR로 읽고, 원문을 확인한 뒤 쉬운 설명과 다음 진료 질문을 생성합니다.
- **문서 기반 후속 질문**에서 답변에 사용한 원문을 확인합니다. 근거가 부족해 답변이 보류되면 의료진 질문 목록에 추가할 수 있습니다.

## 설치 및 실행

### 배포 앱에서 실제 AI 기능 시연

[배포 앱](https://clinic-visit-card-gxrykizwivvgnqfytwgrvf.streamlit.app/)에서 **설정 · 실행 환경 → 실제 AI 상담**을 선택합니다. 배포 서버의 OpenRouter 설정으로 모델을 호출하므로 방문자는 별도 API 키 없이 체험할 수 있습니다.

가상의 증상으로 상담을 시작해 진료 카드를 만든 뒤, 문서 탭에 [가상 안내문 이미지](./samples/demo_notice.png)를 올려 OCR과 문서 분석을 확인할 수 있습니다. 상담 주제는 자유롭게 입력할 수 있습니다. 외부 모델을 호출하는 시연에는 가상 자료를 사용해 주세요.

<a id="server"></a>

### Ollama로 실제 AI 기능 실행

Python 3.11 또는 3.12와 Ollama가 설치된 환경에서 실행합니다. Ollama가 모델 백엔드를 제공하고, Streamlit이 웹 화면을 실행합니다.

**터미널 1 · 모델 백엔드 시작**

```bash
ollama serve
```

이미 Ollama가 실행 중이면 이 단계는 생략합니다.

**터미널 2 · 모델 다운로드 및 웹 화면 실행**

```bash
git clone https://github.com/kyeoon/clinic-visit-card.git
cd clinic-visit-card/LLMfinal

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ocr.txt

ollama pull qwen3:8b
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export OLLAMA_MODEL=qwen3:8b

python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

앱을 실행한 컴퓨터에서는 [localhost:8501](http://localhost:8501)에 접속합니다. 별도 Linux 서버에서 실행했다면 확인할 컴퓨터에서 아래 SSH 터널을 실행한 뒤 같은 주소에 접속합니다.

```bash
ssh -N -L 8501:127.0.0.1:8501 사용자명@서버주소
```

### 오프라인 체험

Windows에서 `LLMfinal/run.bat`을 실행한 뒤 **설정 · 실행 환경 → 오프라인 체험**을 선택합니다. 모델 설치나 API 키 없이 준비된 상담, 진료 카드, 문서 답변 예시를 확인할 수 있습니다.

## 시스템 구성

| 단계 | 처리 방식 |
| --- | --- |
| 상담 → 진료 카드 | 증상과 질문을 구조화하고 환자 발화에서 근거를 확인 |
| 의료 문서 → 쉬운 설명 | 사진을 OCR로 읽고 사용자가 확인한 원문을 기준으로 설명과 질문을 생성 |
| 후속 질문 → 답변 또는 보류 | 카드와 저장 문서의 근거를 확인하고, 인용 원문을 답변과 함께 표시 |

검색 방식 비교와 QLoRA 미세조정은 별도로 평가했습니다. 앱의 Ollama 실행에는 기본 Qwen3-8B를 사용합니다. [실험 방법과 결과](./experiments/README.md)

## 기술 스택

| 영역 | 기술 |
| --- | --- |
| 웹 앱 | Python, Streamlit |
| 언어 모델 | Ollama · Qwen3-8B, 배포 시 OpenRouter |
| OCR | PaddleOCR, 배포 시 Tesseract |
| 저장 및 내보내기 | SQLite, 인쇄용 HTML |
| 실험 | BM25, BGE-M3, Hybrid 검색, QLoRA |

## 프로젝트 구조

```text
LLMfinal/
├── README.md
├── 20243704_김서연_최종발표자료.pdf
├── app.py          # 로컬·서버 실행
├── cloud_app.py    # Streamlit 배포
├── run.bat         # Windows 실행
├── src/            # 상담, 카드, 문서 분석, OCR
├── samples/        # 시연용 가상 데이터
├── tests/          # 서비스 자동 테스트
├── experiments/    # 실험 코드, 데이터, 결과
└── docs/           # 시연 화면
```

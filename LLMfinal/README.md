# 진료실에 가져가는 한 장

[웹에서 실행하기](https://clinic-visit-card-gxrykizwivvgnqfytwgrvf.streamlit.app/) · [발표자료 PDF · 21장](20243704_김서연_최종발표자료.pdf) · [실험 재현 방법](experiments/README.md) · [평가 결과](experiments/README.md#results)

> 모델이 응답하지 않으면 **설정 · 실행 환경 → 오프라인 체험**에서 예시를 확인할 수 있습니다.

직접 대화하거나 ChatGPT 공유 링크로 가져온 상담을 진료 카드로 정리하고, 진료 후 안내문에서 확인할 수 있는 정보와 의료진에게 다시 물어볼 질문을 구분합니다.

| 실행 방식 | 준비물 | 모델 및 사진 인식 |
| --- | --- | --- |
| [웹 시연](#web) | 브라우저, 인터넷 | OpenRouter 무료 모델 · Tesseract |
| [서버에서 원래 환경 재현](#server) | Linux, Python 3.11 또는 3.12, Ollama | Qwen3-8B · PaddleOCR |
| [Windows 실행](#windows) | Python 3.11 또는 3.12 | 오프라인 체험 또는 별도 모델 연결 |

<a id="web"></a>
## 1. 웹에서 상담부터 문서 분석까지

1. [배포 앱](https://clinic-visit-card-gxrykizwivvgnqfytwgrvf.streamlit.app/)을 열고 **설정 · 실행 환경 → 실제 AI 상담**을 선택합니다. 배포 서버에 키가 등록돼 있어 방문자가 키를 발급받거나 모델을 설치할 필요가 없습니다. Ollama 연결 실패 시 OpenRouter를 사용하는 설정을 유지합니다.
2. **상담**에서 ‘지난주부터 오른쪽 손목이 아파요’라고 보내고 후속 질문에 답한 뒤 **이 상담으로 진료 카드 만들기**를 누릅니다. 빠르게 확인하려면 **상담 원문 직접 붙여넣기**에 아래 두 줄을 넣고 입력창 밖을 클릭한 다음 **진료 준비 카드 만들기**를 누릅니다.

   ```text
   환자: 지난주부터 오른쪽 손목이 아파요.
   환자: 다음 진료는 언제 받아야 하나요?
   ```

3. **진료 카드**에서 증상과 질문을 확인합니다. 재진 질문이 없으면 직접 추가합니다.
4. [가상 외래 안내문 PNG](samples/demo_notice.png)를 다운로드합니다. **문서 → 사진 올리기 → 글자 읽기**를 누릅니다. PNG 또는 JPG 한 장을 사용합니다(10MB 이하, 2천만 픽셀 이하).
5. **OCR 원문 확인·수정**에서 사진과 대조합니다. 특히 ‘추적 관찰을 위해 2주 후 외래 방문.’의 숫자와 단위를 확인하고 **원문 저장**을 누릅니다. 사진을 읽지 못하면 같은 문장을 직접 입력해 저장할 수 있습니다.
6. **저장된 문서로 질문 분석**은 카드에 이미 있는 질문과 문서 근거를 연결합니다. **쉬운 설명과 다음 진료 질문 만들기**는 원문, 쉬운 설명, 새 질문 후보를 표시합니다.
7. **이 문서로 질문하기**에서 ‘언제 다시 방문하나요?’와 ‘2주 뒤에 완전히 회복되나요?’를 각각 물어봅니다. 안내문은 방문 시점만 명시하므로 첫 답변에는 2주 후라는 근거가, 두 번째에는 답변 보류가 기대됩니다. 보류된 질문은 의료진에게 물어볼 질문 목록에 추가할 수 있습니다.

사진은 앱 서버에서 읽습니다. 상담과 분석용 문서 텍스트는 외부 모델 제공업체에 전송될 수 있으므로 가상 자료만 사용하세요. 무료 모델은 호출마다 달라질 수 있고 한도나 대기 시간이 있습니다. 카드 생성은 초안과 검토를 순차 실행합니다. 탭을 새로고침하면 보관함이 바뀌므로 필요한 결과는 **카드 내보내기**로 먼저 저장하세요.

<a id="server"></a>
## 2. Linux 서버에서 Ollama와 Qwen3-8B 실행

[기존 평가 기록](experiments/README.md#results)과 같은 모델을 지정하는 방법입니다. 웹 시연의 응답과 다를 수 있습니다. 서버에 Git, Python과 venv, curl이 필요합니다. 아래 명령은 Bash 기준입니다.

### 코드와 의존성 준비

```bash
git clone https://github.com/kyeoon/clinic-visit-card.git
cd clinic-visit-card/LLMfinal
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ocr.txt
```

이미 내려받았다면 최신 코드의 `LLMfinal`에서 시작합니다. 기존 Conda 환경을 활성화했다면 venv 생성과 활성화는 생략합니다. 사진 없이 텍스트만 분석하려면 `requirements.txt`만 설치합니다. PaddleOCR은 첫 사진 처리 시 모델 다운로드가 필요할 수 있습니다.

### 터미널 A · Ollama 실행

[Linux 설치 안내](https://docs.ollama.com/linux)에 따라 Ollama를 설치하고 `ollama --version`으로 확인합니다. 이미 실행 중이면 아래 서버를 중복 실행하지 않습니다.

```bash
export OLLAMA_HOST=127.0.0.1:11434
# 기존 모델 저장소가 따로 있다면 serve 전에 실제 경로로 지정
# export OLLAMA_MODELS=/data/계정/ollama-models
ollama serve
```

### 터미널 B · 모델 다운로드와 앱 실행

서버에 새 터미널을 열고 저장소의 `LLMfinal`로 이동합니다. 직접 설치한 Ollama가 PATH에 없으면 두 터미널 모두에서 `ollama`를 실행 파일의 절대 경로로 바꿉니다.

```bash
source .venv/bin/activate
export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export OLLAMA_MODEL=qwen3:8b
ollama list
ollama pull qwen3:8b
curl -fsS "$OLLAMA_BASE_URL/api/tags"
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

목록에 `qwen3:8b`가 이미 있으면 pull을 생략합니다. 연결 거부는 터미널 A와 포트를, 모델이 보이지 않으면 실행 중인 Ollama의 모델 저장 경로를 확인합니다. Conda 사용 시 첫 줄은 해당 환경 활성화 명령으로 바꿉니다.

<a id="windows"></a>
## 3. Windows 로컬 실행

Windows에서 Python 3.11 또는 3.12를 설치한 뒤 **run.bat**을 실행합니다. 처음에는 가상환경과 패키지를 설치하므로 인터넷 연결이 필요합니다. 실행 중에는 터미널을 열어 둡니다.

### 손목 통증 예시 체험

1. 상단 **설정 · 실행 환경 → 오프라인 체험**을 선택하고 상담 내용을 읽은 뒤 **진료 카드 열기**를 누릅니다.
2. 질문을 수정하거나 확인 완료로 표시하고, **카드 내보내기**로 인쇄용 HTML을 저장합니다.
3. **예시 문서로 이동 → 예시 문서 불러오기**에서 원문과 쉬운 설명을 비교하고 추천 질문을 카드에 추가합니다.
4. **후속 질문과 근거 보기**에서 재진 시점과 회복 기간에 대한 답변 차이를 확인합니다. 보류된 질문도 카드에 추가할 수 있습니다.

[samples/wrist_preview.json](samples/wrist_preview.json)은 기존 사례를 바탕으로 재구성한 예시입니다. 모델을 호출하지 않으며 편집 내용은 현재 세션에만 유지됩니다. **체험 초기화**로 처음부터 다시 볼 수 있습니다.

### PowerShell에서 직접 설치

`LLMfinal`은 진료 준비 상담, 진료 카드, 문서 기능을 실행할 수 있는 독립 폴더입니다. 아래 명령은 Windows PowerShell에서 `LLMfinal` 폴더를 열고 실행합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

브라우저에서 [로컬 앱](http://localhost:8501)을 엽니다.

### 샘플 사용법

- `samples/demo_case.json`의 `conversation`을 상담 원문 입력란에 붙여 넣고 카드를 만듭니다. `memo`와 `questions`는 결과를 비교할 때 사용합니다.
- 문서 탭에서 같은 JSON의 `document`를 붙여 넣고 원문을 저장한 뒤 분석합니다. OCR을 확인하려면 `samples/demo_notice.png`를 사용합니다.

### 선택 사항 · OpenRouter와 재배포

로컬에서는 **설정 · 실행 환경 → 실제 AI 상담**에서 키를 입력하고 Ollama 연결 실패 시 무료 모델 사용을 선택할 수 있습니다. Streamlit Community Cloud에 직접 배포하려면 `main`의 `LLMfinal/cloud_app.py`를 지정하고 **Advanced settings → Secrets**에 `OPENROUTER_API_KEY = "발급받은 키"`를 등록합니다. 키는 커밋하지 않습니다. 저장소 루트의 `packages.txt`가 한국어·영어 Tesseract 설치에 필요합니다.

## 로컬 자동 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

자동 테스트는 임시 DB와 모의 모델 응답을 사용합니다. 실제 모델 연결과 응답 품질은 위 절차로 별도 확인합니다.

실제 Ollama 응답까지 점검하려면 서버에서 모델을 실행하고 아래 명령으로 상담 흐름을 확인합니다.

```bash
mkdir -p data
python check_interview_live.py --scenario all --output data/interview-flow-check.json
```

## 앱과 실험의 차이

앱은 환자 발화, 저장한 문서, 진료 때 들은 답변 메모를 참고합니다. 후속 답변에서 출처와 인용 원문을 대조하고 답변이 근거와 맞는지 다시 검토합니다. 문서가 바뀌면 새로 질문하세요. 진단이나 처방은 제공하지 않습니다.

[실험 폴더](experiments/README.md)에 검색 방식 비교, 답변 가능성 판정, QLoRA 학습 코드와 평가 데이터를 모았습니다. 진료 사례에서 미세조정 효과가 확인되지 않아 앱에 학습한 어댑터를 적용하지 않았습니다. 앱 실행 시 실험용 임베딩 모델이나 학습 패키지를 설치할 필요가 없습니다.

## 저장 및 실행 범위

- 개인용 `app.py`는 카드, 초안, 후속 대화를 `data/cards.sqlite3`에 저장합니다. 같은 앱에 접속한 사용자가 보관함을 공유하므로 개인용으로만 사용합니다.
- 배포용 `cloud_app.py`는 세션별 임시 보관함을 사용합니다. 오프라인 체험도 세션 종료 후 변경 사항이 유지되지 않습니다.
- 공유 링크 가져오기 등 선택 설치는 [서버 안내](#server-checks)를 참고하세요.

## 시연 화면

가상의 손목 통증 사례로 직접 실행한 화면입니다. 처음 두 화면은 OpenRouter로 상담하고 만든 카드입니다. 문서 화면은 오프라인 체험에 포함된 안내문 예시입니다. 이미지를 누르면 원본이 열립니다.

| ① 진료 준비 상담 | ② 진료 카드 |
| --- | --- |
| [![통증이 심해지는 시간과 일상생활의 불편을 묻는 상담](docs/screenshots/consultation.png)](docs/screenshots/consultation.png) | [![환자 발화를 정리한 메모와 의료진에게 물어볼 질문](docs/screenshots/card.png)](docs/screenshots/card.png) |
| **③ 인쇄용 HTML** | **④ 문서 설명과 다음 진료 질문** |
| [![인쇄하거나 PDF로 저장할 수 있는 진료 카드](docs/screenshots/print.png)](docs/screenshots/print.png) | [![안내문 원문과 쉬운 설명, 추가할 질문](docs/screenshots/document.png)](docs/screenshots/document.png) |

<a id="server-checks"></a>
## 서버 추가 검증

기본 환경은 [제출본 실행 안내](README.md#server)를 따릅니다. 아래는 추가 기능과 수동 검증 절차입니다.

## ChatGPT 공유 링크 가져오기

기존 앱 환경에 선택 기능을 설치합니다. 아래 예시의 `$HOME`는 본인 서버 작업 경로에 맞춥니다.

```bash
export PLAYWRIGHT_BROWSERS_PATH=$HOME/playwright-browsers
python -m pip install --no-cache-dir -r requirements-share.txt
python -m playwright install chromium
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

실제 모델에서 새 상담을 열고 공개된 가상 상담 공유 링크를 가져옵니다. 원래 대화의 순서, 환자와 AI 구분, 날짜 정정이 유지되는지 확인하고 카드를 생성합니다. 가져오기에 실패하는 링크는 오류가 표시되고 상담 원문을 붙여넣을 수 있어야 합니다. 기존 모델 입력 길이를 초과하면 상담 입력란에서 내용을 줄인 뒤 다시 시도합니다.

코드 작성 단계에서 로컬 설치 및 실행은 수행하지 않았습니다. 아래 절차로 서버에서 처음 검증합니다. Python 3.11 또는 3.12 Linux 환경을 권장합니다.

## 1. 앱 설치

폴더 전체를 서버에 복사하고 해당 폴더에서 실행합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-ocr.txt
```

OCR은 CPU에서 실행하며 처음 사진을 읽을 때 한국어 모델을 다운로드합니다. 최초 설치와 모델 다운로드에는 인터넷 접속이 필요합니다. libGL.so.1 또는 libgomp.so.1 오류가 나면 서버 관리자에게 해당 시스템 라이브러리 설치를 요청합니다.

## 2. Ollama 준비

서버에 Ollama가 있는지 확인합니다.

```bash
ollama --version
nvidia-smi
```

Ollama가 없다면 서버의 설치 권한과 정책에 맞춰 https://docs.ollama.com/linux 안내대로 설치합니다. 기존 공용 Ollama가 있다면 관리자에게 사용 포트를 확인합니다. 개인 인스턴스를 시작할 때는 별도 SSH 창에서 아래 명령을 실행하고 유지합니다.

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve
```

이미 해당 포트에서 Ollama가 실행 중이면 기존 인스턴스를 사용합니다. 다른 서버 터미널에서 모델을 준비합니다.

```bash
ollama pull qwen3:8b
curl http://127.0.0.1:11434/api/tags
```

## 3. 앱과 브라우저 연결

가상환경을 활성화한 서버 터미널에서 실행합니다.

```bash
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export OLLAMA_MODEL=qwen3:8b
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Windows PowerShell에서 실제 계정과 주소를 넣습니다.

```powershell
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:8501:127.0.0.1:8501 계정@서버주소
```

Windows 브라우저에서 http://127.0.0.1:8501 을 엽니다.

## 4. 샘플 및 실제 LLM 검증

1. 샘플 데모에서 상담을 불러와 카드를 생성합니다. 안내문 연결 후 재방문 질문만 근거가 생기는지 확인합니다.
2. 사이드바에서 실제 모델을 선택하고 새 상담 작성 체크박스를 선택합니다. 새 카드를 생성하면 기존 저장 카드가 교체됩니다.
3. 가상 상담을 불러와 분석합니다. 화요일 정정과 두 번의 반복이 메모에 반영되는지 확인합니다.
4. 상담에 `AI: 위염일 가능성도 있습니다.`를 추가해 다시 분석합니다. 환자의 확정 진단으로 기록되지 않아야 합니다.
5. 문서 내용에 `추적 관찰을 위해 2주 후 외래 방문.`을 입력하고 분석합니다. 재방문 질문에 정확한 인용문이 연결되고 검사 질문은 미해결이어야 합니다.
6. 확인 완료를 누르고 서버 앱을 종료한 뒤 다시 실행합니다. 메모와 질문 상태가 복원되어야 합니다.
7. 질문을 수정하면 근거와 완료 상태가 초기화되어야 합니다. 새 질문을 추가한 후 문서를 다시 분석하면 새 질문도 분석 대상에 포함됩니다.
8. 모델 응답을 기다리는 동안 다른 서버 창에서 `ollama ps`와 `nvidia-smi`로 GPU 사용을 확인합니다.

## 5. OCR 검증

문서 편집기로 아래 가상 안내문을 큰 글씨로 작성하고 PNG 스크린샷을 저장합니다.

```text
가상 외래 안내문
추적 관찰을 위해 2주 후 외래 방문.
```

1. 실제 모델 모드에서 사진을 첨부하고 글자 읽기를 누릅니다.
2. 원본과 추출된 문장을 대조합니다. 특히 `2주`가 정확한지 확인합니다.
3. 인식 오류가 있으면 문서 내용 칸에서 수정한 뒤 분석합니다.
4. 재방문 질문에는 근거가 연결되고 검사 질문은 미해결인지 확인합니다.
5. 빈 사진은 읽기 실패 메시지를 표시하고 기존 저장 카드를 유지해야 합니다.

## 6. 실패 처리 검증

앱을 시작할 때 OLLAMA_BASE_URL을 사용하지 않는 포트로 설정하면 카드 생성 시 오류가 표시되어야 합니다. 이후 올바른 주소로 앱을 재시작하고 기존 카드가 유지되는지 확인합니다. 서버 응답 제한은 180초입니다. 입력 자료는 요청당 6,000자로 제한하며 초과 입력은 오류로 알립니다.

오류 보고에는 수행한 단계, 터미널 오류, 모델 이름, `python --version`, `pip show paddleocr paddlepaddle streamlit`, `ollama --version` 결과를 함께 남기면 재현하기 쉽습니다.

## 현재 범위

사진의 텍스트 추출, 사용자 검토, 질문별 근거 연결과 쉬운 설명을 지원합니다. 원문 문자열 검증은 인용의 존재를 검사하며 답변의 의미적 정확성은 위 사례로 확인해야 합니다. 여러 문서 누적, 표 구조 인식, 이미지 내 근거 영역 표시, 공유 링크 자동 가져오기, 독립적인 자유 대화는 후속 구현 대상입니다. 현재 저장 단위는 사용자 한 명의 카드 한 개입니다.

API 참고 문서는 https://docs.ollama.com/api/chat 과 https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html 입니다.

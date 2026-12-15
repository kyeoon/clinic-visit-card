# 서버 설치와 검증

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

# 공개 정답 기반 자동 검증 학습 데이터

현재는 사람의 개별 승인 없이 공개 데이터의 원래 정답과 자동 변환 검사로 학습 자료를 준비합니다. 기존 검토 화면은 선택 사항이며 열거나 280개를 승인할 필요가 없습니다.

## 출처와 사용 범위

KLUE authors (2021)의 [KLUE-MRC](https://huggingface.co/datasets/klue/klue)를 사용합니다. [공식 라이선스](https://github.com/KLUE-benchmark/KLUE/blob/main/License.md)는 CC BY-SA 4.0입니다. 변환 데이터 공유 시 저작자·출처·변경 내용과 동일 라이선스를 유지합니다. 의료 특화 자료가 아니라 일반 한국어 독해 자료입니다. 새로운 가상 진단서나 질문은 만들지 않았습니다.

## 자동 선별 기준

- 고정 버전 원본 파일의 SHA256을 확인합니다.
- 원문의 답변 가능/불가능 라벨과 질문을 유지합니다.
- 답변 가능 사례는 question_type=1만 사용하고, 모든 원본 정답 위치가 실제 문자열과 일치하는지 확인합니다. 모든 주석이 동일한 한 문장에 포함되어야 합니다.
- 복합 유형, 여러 문장에 걸친 정답, 주석 사이 근거 문장 불일치는 제외합니다.
- 답변 불가 사례는 원본 is_impossible=true, question_type=3을 사용하며 근거 목록을 비웁니다. 그 사례에 포함된 답처럼 보이는 문자열을 정답으로 채택하지 않습니다.
- 원문 전체를 문장 단위로 보존합니다. 정답 문장만 입력에 남기지 않습니다.
- 제목 또는 원문으로 연결된 문서는 같은 split에 둡니다. 원본 validation은 프로젝트 test에만 사용하며 이와 겹치는 train 문서는 학습에서 제외합니다.
- 검증 파일을 읽을 때도 원문·질문·라벨·근거 ID를 다시 검사합니다.

`reviewed=false`는 로컬 사람이 검수하지 않았다는 뜻입니다. `validation.method=public_label_automatic_v1`, `status=passed`, `human_reviewed=false`를 별도로 기록합니다. 임의의 미검수 파일을 통과시키도록 검사를 없애지는 않았습니다.

## 준비된 분량

| 분할 | 답변 가능 | 답변 불가 | 합계 |
| --- | ---: | ---: | ---: |
| train | 100 | 100 | 200 |
| validation | 20 | 20 | 40 |
| test | 20 | 20 | 40 |

자동 기준을 먼저 적용한 뒤 고정된 순서로 균형 표본을 뽑았습니다. 이전 미검수 후보 280개와 동일한 사례 집합은 아닙니다. 같은 설정으로 다시 생성하면 동일한 결과가 나옵니다. 원본 파일에서 길이 제한 5,576개, 복합 유형 3,373개, 근거 문장 불일치 106개, 문장 경계를 넘는 정답 8개가 제외되었습니다(기존 test와 겹치는 train 제외 이후 집계). 이 수치는 최종 280개에서 빠진 개수가 아닙니다.

## 실행

```bash
python -m pip install -r requirements-data.txt
python build_public_gate_data.py --output data/klue_gate_auto_v1
python gate_data.py data/klue_gate_auto_v1/automatic.jsonl
```

최초 실행은 고정 버전 공개 파일을 다운로드합니다. 이미 캐시가 있으면 `--offline`을 추가해 재생성할 수 있습니다. 출력 폴더가 있으면 덮어쓰지 않으므로 다른 경로를 지정하세요. 데이터 파일은 `data/`에 있어 Git에 포함되지 않으며 서버에서 동일 명령으로 생성합니다.

검사 통과 후 CUDA 학습 환경에서:

```bash
python train_gate.py --dataset data/klue_gate_auto_v1/automatic.jsonl --output data/gate-auto-smoke --max-steps 2
python train_gate.py --dataset data/klue_gate_auto_v1/automatic.jsonl --output data/gate-auto-run1 --epochs 3
GATE_DEVICE=cuda python evaluate_gate.py --dataset data/klue_gate_auto_v1/automatic.jsonl --output data/gate-auto-before.jsonl
GATE_DEVICE=cuda python evaluate_gate.py --dataset data/klue_gate_auto_v1/automatic.jsonl --adapter data/gate-auto-run1/adapter --output data/gate-auto-after.jsonl
```

환경 설치·GPU 메모리·Ollama 정리 방법은 [MODEL_IMPROVEMENT.md](MODEL_IMPROVEMENT.md)를 따르세요. 여기까지 코드와 데이터를 준비했으며 실제 GPU 학습은 별도로 실행해야 합니다.

산출물은 `automatic.jsonl`(학습/검증/test), `manifest.json`(버전·해시·통계), `excluded.jsonl`(제외 ID·이유), `ATTRIBUTION.md`(출처·라이선스)입니다. 검토 화면이 필요하면 생성 명령에 `--review-ui`를 추가할 수 있지만 필수는 아닙니다. 예전 `data/klue_gate_v1/` 후보는 유지하며 자동 통과로 바꾸지 않습니다.

## 평가에서 구분할 점

정답 문자열 위치가 맞다고 해서 그 문장만으로 의미상 충분한 근거임이 보장되지는 않습니다. 근거 ID는 **자동 변환한 대리 라벨**입니다. 성능은 동일한 자동 라벨 테스트셋의 학습 전후 비교로 보고하고, 사람 검증된 정답 정확도나 의료 안전성으로 표현하지 마세요.

어려운 유형을 제외했으므로 이 결과는 제한된 단순 독해/답변 보류 실험입니다. 복합 추론이나 일반 임상 사례로 바로 일반화할 수 없습니다. 공개 데이터가 기반 모델의 사전학습에 포함되었는지도 확인되지 않았습니다. 기존 의료 평가 9개는 별도로 유지하고 학습·설정 조정에 재사용하지 않습니다. 1200자 제한도 2048토큰 이내를 보장하지 않으므로 학습 시 토큰 길이 검사를 유지합니다.

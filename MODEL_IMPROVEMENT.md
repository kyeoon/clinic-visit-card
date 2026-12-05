# 임베딩 검색과 QLoRA 실험

현재 추가된 것은 검색 구현과 학습·평가 파이프라인입니다. 학습 완료된 가중치나 성능 향상을 포함하지 않습니다. 기존 9개 평가 사례는 학습 데이터가 아니며, 작은 평가셋의 100% 결과를 일반 성능으로 해석하지 않습니다.

## 1. 임베딩 검색부터 비교

현재 카드의 환자 발화, 확인된 OCR 문서, 환자가 작성한 의료진 답변 메모만 검색합니다. 이전 AI 답변과 생성된 요약은 근거에서 제외합니다. 문장/줄별로 나눈 뒤 상위 4개를 원문 순서로 반환합니다.

| 방식 | 구현 |
| --- | --- |
| `bm25` | 기존 단어·한글 bigram 검색 |
| `dense` | BGE-M3 정규화 임베딩 내적 |
| `hybrid` | BM25와 dense 순위의 RRF 합산 (`k=60`) |

벡터 DB 서버는 필요 없습니다. 최초 질문 시 임베딩을 계산하고 `data/embeddings.sqlite3`에 내용·모델 버전별로 저장합니다. 변경된 원문만 다시 계산하며 캐시는 다른 카드의 문장을 검색 대상으로 추가하지 않습니다. 삭제된 문장의 벡터는 캐시에 남을 수 있습니다. 캐시를 삭제하면 다음 검색에서 재생성됩니다. 긴 입력은 자동으로 자르지 않고 오류로 알립니다.

서버의 기존 Conda 환경에서:

```bash
cd /data/20243704/clinic-visit-card
conda activate /data/20243704/clinic-env
python -m pip install -r requirements-retrieval.txt
export EMBEDDING_DEVICE=cpu

python evaluate_followup.py --dataset data/followup_eval_v2.jsonl --retrieval-only --retrieval bm25 --output data/retrieval-bm25.jsonl
python evaluate_followup.py --dataset data/followup_eval_v2.jsonl --retrieval-only --retrieval dense --output data/retrieval-dense.jsonl
python evaluate_followup.py --dataset data/followup_eval_v2.jsonl --retrieval-only --retrieval hybrid --output data/retrieval-hybrid.jsonl
```

`data/followup_eval_v2.jsonl`은 서버에서 검수한 자료가 있는 경우의 경로입니다. 기존 `samples/followup_eval.jsonl`에는 경과 확인과 재방문을 구분하기 전 정답이 있으므로 그대로 실험 결론에 사용하지 마세요. 출력 파일은 덮어쓰지 않습니다. 재실행 시 새 이름을 지정하세요.

Ollama가 실행 중인 상태에서 답변까지 비교:

```bash
OLLAMA_MODEL=qwen3:8b python evaluate_followup.py --dataset data/followup_eval_v2.jsonl --modes C --retrieval hybrid --gate ollama --output data/followup-hybrid.jsonl
```

근거가 4문장 이하인 짧은 문서는 모든 방식이 같은 원문을 가져올 수 있습니다. 검색 성능은 정답 근거 포함률과 실제 선택 원문을 함께 확인하세요. 개선을 확인하려고 평가 질문을 학습에 넣으면 안 됩니다. 기존 실제 사용 자료 중 더 긴 문서에서 별도로 검증하는 편이 적절합니다.

## 2. 무엇을 미세조정하는가

Qwen3-4B의 **답변 가능 여부와 근거 선택**을 QLoRA로 학습합니다. 의료 지식이나 특정 환자의 진단을 외우도록 학습하지 않습니다. 생성은 기존 Ollama 모델이 담당하며 원문 인용 검사와 의미 검토도 유지합니다.

입력: 현재 질문·이전 대화·출처가 구분된 원문.

출력: `{"answerable": true, "evidence_ids": ["s2"]}` 또는 `{"answerable": false, "evidence_ids": []}`.

HF/adapter 판정에서 선택한 원문만 답변 생성 단계에 전달합니다. 존재하지 않는 ID, 중복 ID, 판정과 근거의 불일치는 실패 처리합니다. 모델 오류를 임의의 의료 답변으로 대체하지 않습니다.

## 3. 검수된 학습 자료 준비

새 가상 문서를 자동으로 만들지 않습니다. 사용 권한이 확인된 공개 문서나 비식별·사용 허가된 자료를 확보하고, 문서별 질문·답변 가능 여부·정확한 근거를 검수해야 합니다. 현재 평가 사례만으로는 독립적인 학습/검증/테스트를 충족할 수 없습니다.

기존 평가 자료를 검토용 형식으로 변환할 수 있습니다:

```bash
python prepare_gate_data.py --dataset data/followup_eval_v2.jsonl --output data/gate-test-draft.jsonl
```

이 명령은 기존 문서와 질문을 변환할 뿐이며 `reviewed=false`, `split=test`로 내보냅니다. 정답은 자동으로 확정하지 않습니다. 기존 테스트 문서를 train으로 옮기지 마세요. 학습용 자료는 별도로 마련하여 아래 형식의 JSONL에 합칩니다.

```json
{"id":"unique-question-id","scenario_id":"case-id","document_id":"source-document-id","split":"train","reviewed":true,"provenance":"출처 URL/문서 식별자 및 사용 허가·라이선스","question":"문서로 확인할 질문","sources":[{"kind":"사용자가 확인한 OCR 문서","text":"원문의 실제 문장"}],"target":{"answerable":false,"evidence_ids":[]}}
```

위 행은 형식 설명용이며 학습 사례가 아닙니다. `sources` 배열 순서대로 `s1`, `s2`를 부여합니다. 선택 필드 `history`는 `role`과 `content`를 가진 대화 목록입니다. AI 발화는 문맥일 뿐 근거가 아닙니다.

- 같은 문서에서 만든 질문 변형들은 같은 split에 둡니다. 문서/시나리오 ID 또는 전체 원문이 같은데 split이 다르면 검사에서 거절합니다.
- train, validation에는 각각 답변 가능/불가능 사례가 모두 필요합니다. test는 학습·설정 조정에 사용하지 않습니다.
- 회복 기간과 재진 시점 혼동, 의증과 확정 혼동, 답이 없는 질문, 부정·정정·상충 사례를 포함합니다. 수량보다 실제 실패 유형을 다루는 정확한 라벨이 우선입니다.
- 동일 문서의 일부만 잘라 담는 경우도 같은 `document_id`를 유지하세요. 자동 검사만으로 모든 의미적 중복을 찾아내지는 못합니다.

```bash
python gate_data.py data/gate-reviewed.jsonl
```

## 4. GPU 서버에서 학습

기존 앱 환경과 분리된 환경을 권장합니다. 아래는 새 환경을 처음 만들 때의 명령입니다.

```bash
conda create -p /data/20243704/clinic-train python=3.11 -y
conda activate /data/20243704/clinic-train
cd /data/20243704/clinic-visit-card
python -m pip install -r requirements.txt -r requirements-training.txt
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA 없음')"
```

GPU에서 앱/Ollama와 학습을 동시에 돌리지 마세요. Ollama에 로드된 모델은 `ollama ps`로 확인하고 `ollama stop qwen3:8b`로 해제할 수 있습니다. 서버에서 실행 파일이 PATH에 없다면 `/data/20243704/ollama/bin/ollama`를 사용하세요. 4-bit 학습도 GPU 여유 메모리와 입력 길이에 따라 메모리가 부족할 수 있습니다.

```bash
# 먼저 짧은 실행으로 환경 확인 (품질 평가용 모델 아님)
python train_gate.py --dataset data/gate-reviewed.jsonl --output data/gate-smoke --max-steps 2

# 본 학습: NF4 4-bit, LoRA r=16, alpha=32, batch=1, accumulation=8
python train_gate.py --dataset data/gate-reviewed.jsonl --output data/gate-run1 --epochs 3
```

프롬프트 토큰은 loss에서 제외하고 JSON 답변만 학습합니다. 검증 loss가 가장 낮은 체크포인트를 선택해 `data/gate-run1/adapter`로 저장합니다. 데이터 해시·기반 모델 버전·설정은 `training_metadata.json`에 기록됩니다. 처음에는 모델 다운로드가 필요합니다. 재현 실험은 `--revision`과 `GATE_REVISION`에 같은 모델 commit을 지정하세요.

## 5. 동일 모델의 학습 전후 비교

학습 프로세스 종료 후 각각 별도 프로세스로 실행하여 GPU 메모리를 반환합니다. HF 기반 모델과 adapter 모델 모두 동일한 test 원문/질문/출력 스키마를 사용합니다.

```bash
GATE_DEVICE=cuda python evaluate_gate.py --dataset data/gate-reviewed.jsonl --output data/gate-before.jsonl
GATE_DEVICE=cuda python evaluate_gate.py --dataset data/gate-reviewed.jsonl --adapter data/gate-run1/adapter --output data/gate-after.jsonl
```

비교 지표는 오류를 포함한 답변 가능 판정 정확도, 답변 가능 사례의 근거 ID 집합 일치율, 오답 허용률(false positive), 과잉 거절률(false negative), 출력 오류 수입니다. 오류는 별도 집계하며 정답으로 처리하지 않습니다. 시간에는 첫 모델 로딩이 포함되므로 순수 추론 속도로 해석하지 마세요. 개선되지 않으면 기존 판정 모델을 유지합니다.

## 6. 앱에 적용

먼저 임베딩 검색만 켜기:

```bash
conda activate /data/20243704/clinic-env
FOLLOWUP_MODE=C RETRIEVAL_METHOD=hybrid EMBEDDING_DEVICE=cpu python -m streamlit run app.py
```

학습 완료 후 기존 앱 환경에 `requirements-training.txt`도 설치하고 적용:

```bash
python -m pip install -r requirements-training.txt
FOLLOWUP_MODE=C RETRIEVAL_METHOD=hybrid GATE_BACKEND=adapter \
GATE_ADAPTER=data/gate-run1/adapter GATE_DEVICE=cpu EMBEDDING_DEVICE=cpu \
python -m streamlit run app.py
```

CPU 판정은 GPU 생성 모델과 메모리 충돌을 줄이지만 느리고 충분한 RAM이 필요합니다(4B FP32 가중치만 약 16GB). `GATE_DEVICE=cuda`는 4-bit로 로드하지만 Ollama와 합산 VRAM을 확인해야 합니다. 미세조정 전 HF 비교는 `GATE_BACKEND=hf`입니다. 기본 설정은 기존 `FOLLOWUP_MODE=A`, `RETRIEVAL_METHOD=bm25`, `GATE_BACKEND=ollama`를 유지합니다. A에서는 검색/사전 판정이 실행되지 않습니다.

최종 비교는 검색 방식을 고정하고 `evaluate_followup.py --modes C --gate hf`와 `--gate adapter`를 각각 실행합니다. 판정기 개선과 검색 개선을 분리해서 보고하세요. 기반 모델이 다른 기존 8B와 학습된 4B의 차이를 미세조정 효과로 단정하지 않습니다.

참고: [BGE-M3](https://huggingface.co/BAAI/bge-m3), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), [PEFT 양자화 학습](https://huggingface.co/docs/peft/en/developer_guides/quantization).

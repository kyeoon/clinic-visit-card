# 검색과 답변 가능성 판정 실험

[발표자료](../20243704_김서연_최종발표자료.pdf) 16~20장의 실험을 위한 별도 코드입니다. 앱과 같은 이름의 모듈이 있으므로 아래 명령은 **LLMfinal에서 가상환경을 활성화한 뒤 experiments로 이동**해서 실행합니다. 결과 파일은 덮어쓰지 않으므로 재실행할 때 출력 이름을 바꾸세요.

## 1. 모델 없이 확인하기

```bash
cd experiments
python -m pip install -r ../requirements.txt
python -m unittest discover -s tests -q
python gate_data.py samples/klue_gate_auto_v1/automatic.jsonl
python evaluate_followup.py --dataset samples/followup_eval_v2.jsonl --retrieval-only --retrieval bm25 --modes B --output data/bm25.jsonl
```

분할은 학습 200건, 검증 40건, 테스트 40건입니다. 검색만 실행하면 답변 관련 지표는 null입니다. evidence_recall은 정답 근거가 검색 결과에 포함된 비율입니다. 자료가 짧고 문서 수가 적어 검색 방식 간 차이를 판단하기 어렵습니다.

| 데이터 | 용도와 출처 |
|---|---|
| [진료 사례 8건](samples/followup_eval.jsonl) → [9건](samples/followup_eval_v2.jsonl) | 기존 8건과 당시 실행 기록을 바탕으로 복원했습니다. 경과 확인과 재방문을 구분해 skin_check를 추가하고 skin_visit을 근거 부족으로 변경했습니다. 서버 원본과 질문 표현이 다를 수 있습니다. |
| [공개 건강정보 16건](samples/public_health_eval.jsonl) · [추가 8건](samples/public_health_holdout.jsonl) | 질병관리청 자료 기반 평가용입니다. [출처와 이용 조건](PUBLIC_HEALTH_EVAL.md)을 확인하세요. |
| [KLUE-MRC 280건](samples/klue_gate_auto_v1/automatic.jsonl) | 한국어 일반 독해 자료에서 자동 선별한 학습·평가용 문항입니다. [저작자와 라이선스](samples/klue_gate_auto_v1/ATTRIBUTION.md) · [버전과 해시](samples/klue_gate_auto_v1/manifest.json) |

## 2. 검색과 생성 비교

다음부터는 Linux Bash 기준입니다. 임베딩 검색은 처음에 BAAI/bge-m3를 내려받습니다.

```bash
python -m pip install -r requirements-retrieval.txt
for method in dense hybrid; do
  python evaluate_followup.py --dataset samples/followup_eval_v2.jsonl --retrieval-only --retrieval "$method" --modes B --output "data/$method.jsonl"
done
```

[Ollama 실행 안내](../README.md#server)에 따라 qwen3:8b를 준비합니다. A는 전체 자료, B는 검색한 자료, C는 검색 후 답변 가능성까지 먼저 판정합니다. 발표의 16문항 비교는 초기 프롬프트입니다. 기본값 revised는 개인에 대한 판단을 구분하도록 수정한 버전입니다.

```bash
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export OLLAMA_MODEL=qwen3:8b
python evaluate_followup.py --dataset samples/public_health_eval.jsonl --modes A B C --prompt-version initial --retrieval bm25 --gate ollama --output data/public-abc.jsonl
python evaluate_followup.py --dataset samples/public_health_holdout.jsonl --modes C --prompt-version revised --retrieval bm25 --gate ollama --output data/holdout.jsonl
```

모델 비교 시 Ollama에 `hf.co/mradermacher/hari-q3-8b-GGUF:Q4_K_M`을 pull하고 OLLAMA_MODEL에 해당 이름을 지정한 뒤 같은 명령에서 출력 경로만 바꿉니다.

## 3. Qwen3-4B QLoRA 학습과 전후 평가

CUDA가 동작하는 별도 Python 3.11 환경을 권장합니다. 학습 대상은 주어진 문장으로 질문에 답할 수 있는지와 근거 문장 ID입니다. 학습된 가중치와 당시 서버 로그는 포함하지 않았습니다. 아래 명령으로 어댑터를 새로 생성합니다.

```bash
python -m pip install -r ../requirements.txt -r requirements-training.txt
python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'"
export GATE_DEVICE=cuda
dataset=samples/klue_gate_auto_v1/automatic.jsonl
python train_gate.py --dataset "$dataset" --output data/trained
for group in gate clinical; do
  file="$dataset"
  if [ "$group" = clinical ]; then file=samples/followup_eval_v2.jsonl; fi
  python evaluate_gate.py --dataset "$file" --dataset-format "$group" --output "data/$group-before.jsonl"
  python evaluate_gate.py --dataset "$file" --dataset-format "$group" --adapter data/trained/adapter --output "data/$group-after.jsonl"
  python compare_gate_results.py "data/$group-before.jsonl" "data/$group-after.jsonl"
done
```

원본 공개 데이터에서 다시 선별하려면 별도 환경에서 아래를 실행합니다. 학습만 할 때는 포함된 JSONL로 충분합니다.

```bash
python -m pip install -r ../requirements.txt -r requirements-data.txt
python build_public_gate_data.py --output data/rebuilt
sha256sum samples/klue_gate_auto_v1/automatic.jsonl data/rebuilt/automatic.jsonl
```

[발표 당시 결과](#results)는 비교용입니다. 모델 버전이나 실행 환경에 따라 새 측정값은 달라질 수 있습니다.

<a id="results"></a>
## 실험 기록

발표 당시 서버 실행 로그를 요약했다. 아래 수치는 각 실험 당시의 결과이며 최신 제출본의 실시간 측정값은 아니다. 원본 로그와 어댑터는 포함하지 않았다.

| 실험 | 비교 | 결과 |
|---|---|---|
| KLUE-MRC 답변 가능성 판정 40건 | 동일 기본 모델 → LoRA 적용 | 정확도 27/40 → 34/40, 답변 가능 문항의 근거 완전 일치율 40% → 65% |
| 별도 진료 사례 9건 | 같은 판정 모델의 학습 전 → 후 | 8/9 → 7/9, 오탐 1건 → 2건 |
| 공개 건강정보 16건, 초기 A/B/C 비교 | 각 방식의 답변 가능성 판정 | A 13/16, B 13/16, C 15/16. 오류 각 0건 |

일반 독해에서 얻은 성능 향상이 진료 사례로 이어지지 않아 Ollama 실행 시 기본 Qwen3-8B를 유지했다. 이 지표는 주어진 자료로 답할 수 있는지에 대한 판정을 측정한다. 임상 진단 정확도를 측정하지 않는다.

위 명령에서 실험별 조건을 확인할 수 있다. 공개 건강정보 16건은 초기 프롬프트 기준이다. 진료 9문항은 당시 서버 파일이 없어 현재 제공하는 복원본과 표현이 다를 수 있다. 무료 웹 모델의 응답은 이 표의 평가 대상에 포함되지 않는다.

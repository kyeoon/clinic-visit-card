# 질문 요구 정보와 근거 일치 판정 실험

현재 어댑터를 바로 서비스 기본값으로 적용하지 않습니다. 기존 basic 프롬프트, 학습 스키마, 가중치, 결과 파일은 유지합니다. alignment는 동일 모델의 프롬프트/출력 구조만 바꿔 비교하는 선택 기능이며 추가 학습이 아닙니다.

## 출력과 검사

`requested_information`, `available_information`, `missing_information`, `information_matches`를 짧게 작성하고, 원문 인용 `support_quotes`와 최종 `answerable`, `evidence_ids`를 반환합니다. 긴 추론 과정은 요청하지 않습니다.

- 정보 충족 여부와 최종 판정이 모순되면 오류입니다.
- 답변 가능일 때 모든 최종 근거 ID에 정확한 원문 인용이 있어야 합니다.
- 답변 불가일 때 관련 정보를 인용할 수 있지만 최종 evidence_ids는 비웁니다.
- 오류를 정답인 거절로 바꾸지 않습니다. 평가의 오류 수에 포함하고 정확도에서는 실패로 계산합니다.

정확한 인용이나 형식 일치는 의미적 충분성의 보장이 아닙니다. 설명 필드도 모델 출력이므로 정답으로 취급하거나 자동으로 새 학습 라벨에 넣지 않습니다. alignment는 더 긴 출력을 생성하므로 속도와 형식 오류도 함께 확인합니다.

## 1. 일반 자료 validation에서 프롬프트 비교

서버의 clinic-train 환경에서 실행합니다. GPU와 torch가 정상 동작하던 환경은 그대로 유지합니다. Ollama는 필요 없습니다.

```bash
conda activate /data/20243704/clinic-train
cd /data/20243704/clinic-visit-card
export GATE_DEVICE=cuda
export GATE_BASE_MODEL=Qwen/Qwen3-4B
stamp=$(date +%Y%m%d-%H%M%S)
adapter=data/gate-auto-20261206-020908/adapter

for strategy in basic alignment
do
  python evaluate_gate.py --dataset data/klue_gate_auto_v1/automatic.jsonl \
    --split validation --strategy "$strategy" --adapter "$adapter" \
    --output "data/gate-validation-${strategy}-${stamp}.jsonl"
done

python compare_gate_results.py "data/gate-validation-basic-${stamp}.jsonl" "data/gate-validation-alignment-${stamp}.jsonl"
```

처음에는 기존 어댑터를 고정해서 프롬프트 효과만 봅니다. 기본 모델에서도 비교하려면 두 실행 모두 `--adapter`를 빼고 새로운 출력 이름을 지정하세요. basic 기반 모델과 alignment 어댑터만 비교하면 학습 효과와 프롬프트 효과가 섞입니다.

## 2. 의료 9개 회귀 검사

```bash
for strategy in basic alignment
do
  python evaluate_gate.py --dataset data/followup_eval_v2.jsonl \
    --dataset-format clinical --split test --retrieval bm25 \
    --strategy "$strategy" --adapter "$adapter" \
    --output "data/gate-clinical-${strategy}-${stamp}.jsonl"
done

python compare_gate_results.py "data/gate-clinical-basic-${stamp}.jsonl" "data/gate-clinical-alignment-${stamp}.jsonl"
```

이 검사는 Ollama 생성 없이 판정 모델만 비교합니다. 질문과 검색 원문을 결과 파일에 기록합니다. 의료 자료에는 문장 ID 정답이 없으므로 근거 집합 일치율은 null입니다. 기존 수동 평가와 같은 BM25 top-4를 사용합니다. 이전 일반 test 40개와 의료 9개는 이미 결과 분석에 노출되었으므로 개발 회귀 자료로 해석하며 최종 독립 성능으로 주장하지 않습니다.

`compare_gate_results.py`는 동일한 사례 ID, 질문, 원문, 정답, 기반 모델·버전, 검색 설정, 데이터 해시인지 확인하고 개선/악화 ID를 모두 출력합니다. 메타데이터가 없는 예전 임시 평가 파일은 새 형식으로 다시 평가해야 합니다.

## 후속 결정

먼저 false positive 감소와 false negative·출력 오류 증가 여부를 validation에서 봅니다. 의료 9개만 보고 설정을 계속 최적화하지 않습니다. 유효하면 기존 공개 **train** 자료의 답변 불가 사례 중 주제는 비슷하지만 질문의 속성·조건에 답하지 않는 사례를 분석합니다. validation/test 사례를 학습 데이터로 이동하지 않습니다.

추가 미세조정용 구조 라벨은 아직 만들지 않았습니다. 이번 설명 출력 자체가 정확한지도 불확실하므로 그대로 정답으로 학습하지 않습니다. 최종 실험을 위한 별도 문서 그룹의 평가셋을 미리 고정하고, 기존 후보에 쓰인 그룹과 겹치지 않게 준비해야 합니다. 이번 변경만으로 성능이 향상됐다고 주장하지 않습니다.

앱에서 선택적으로 사용하려면 HF/adapter 판정에 `GATE_STRATEGY=alignment`를 지정할 수 있습니다. 기본값 basic 및 Ollama 경로는 바뀌지 않았으며 서버 비교 전 서비스 설정 변경은 권하지 않습니다.

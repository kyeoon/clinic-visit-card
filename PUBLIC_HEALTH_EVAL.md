# 한국어 공개 건강정보 근거 평가

`samples/public_health_eval.jsonl`은 질병관리청 국가건강정보포털의 공개 글 4개에서 문장 하나씩을 그대로 발췌한 수업용 평가셋이다. 발췌문과 질문만 제공하며 환자 기록이나 모델이 만든 진단서를 사용하지 않는다. 문항 16개는 답변 가능 8개와 근거 부족 8개다. 근거 부족 여부는 페이지 전체가 아닌 카드에 넣은 발췌문을 기준으로 판단한다.

이 저작물은 질병관리청 국가건강정보포털의 아래 콘텐츠에서 발췌했으며, 해당 저작물은 국가건강정보포털 누리집에서 무료로 사용할 수 있다. 각 페이지의 공공누리 제4유형 표시(출처표시, 상업적 이용금지, 변경금지)를 확인했다. 원문과 직접 작성한 질문·정답은 JSONL에서 각각 별도 필드로 보관한다.

- [직장인에게 흔한 건강 문제와 예방법](https://health.kdca.go.kr/healthinfo/biz/health/ntcnInfo/healthSourc/thtimtCntnts/thtimtCntntsView.do?thtimt_cntnts_sn=121), 손목터널증후군 정의.
- [무릎 관절 손상](https://health.kdca.go.kr/healthinfo/biz/health/gnrlzHealthInfo/gnrlzHealthInfo/gnrlzHealthInfoView.do?cntnts_sn=6744), 무릎 관절의 뼈 구조.
- [요통](https://health.kdca.go.kr/healthinfo/biz/health/gnrlzHealthInfo/gnrlzHealthInfo/gnrlzHealthInfoView.do?cntnts_sn=3796), 개요의 조사 수치.
- [아토피피부염](https://health.kdca.go.kr/healthinfo/biz/health/gnrlzHealthInfo/gnrlzHealthInfo/gnrlzHealthInfoView.do?cntnts_sn=6582), 경과 및 예후.

## 실행

Ollama 서버에서 같은 모델과 자료로 A/B/C를 비교한다.

```bash
conda activate /data/20243704/clinic-env
OLLAMA_BASE_URL=http://127.0.0.1:11434 OLLAMA_MODEL=qwen3:8b \
python evaluate_followup.py \
  --dataset samples/public_health_eval.jsonl \
  --modes A B C --retrieval bm25 --gate ollama \
  --output "data/public-health-$(date +%Y%m%d-%H%M%S).jsonl"
```

모델 없이 파일과 검색 경로만 확인하려면 `--retrieval-only`를 사용한다. 각 사례에는 문서가 하나뿐이므로 검색 근거 회수율은 검색 방식의 우열을 보여주지 않는다.

비교할 때 근거가 부족한 8문항 중 답변한 수와, 답할 수 있는 8문항 중 답변을 보류한 수를 각각 보고한다. 실행 오류가 난 문항도 별도로 센다. 스크립트의 `unsupported_answer` 평균은 정상 처리된 전체 문항이 분모이므로, 근거 부족 문항에 대한 오탐률을 구할 때는 `expected_answerable=false`인 행만 따로 집계한다. 답변 가능 판정이 맞더라도 답변 내용과 실제 인용은 `reference_answer`, `gold_evidence`와 대조한다. `evidence_recall`은 검색된 문서 기준이다.

이 자료는 작은 공개 문서 평가셋이다. 진료 기록의 OCR 오류나 여러 문서 간 상충을 평가하려면 기존 진료 카드 평가셋을 별도로 실행한다. 같은 문항으로 반복해서 프롬프트를 조정하면 이후 결과는 개발 검증으로 표기한다.

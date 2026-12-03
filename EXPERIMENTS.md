# 후속 대화 비교 실험

A는 현재 전체 자료 입력, B는 BM25 검색 상위 4개 원문 입력, C는 B에 답변 가능 여부 사전 판정을 추가합니다. 모든 방식에 기존 인용 검사와 의미 검토를 동일하게 적용합니다. 검색은 외부 라이브러리 없이 단어와 한국어 글자 bigram을 사용합니다. 의미 기반 임베딩 검색은 향후 비교 대상입니다.

서버에서 동일한 모델로 실행합니다.

```bash
python evaluate_followup.py --output data/abc-results-01.jsonl
```

모델 없이 검색 경로만 확인할 수 있습니다.

```bash
python evaluate_followup.py --retrieval-only --output data/retrieval-results-01.jsonl
```

기존 결과를 덮어쓰지 않도록 출력 파일은 새 이름으로 지정합니다. 결과에는 원문과 답변이 포함됩니다. 파일은 기본적으로 Git 제외 경로인 data에 저장합니다.

앱에서 실험 방식을 선택하려면 시작 전에 환경변수를 설정합니다. 기본은 A입니다.

```bash
export FOLLOWUP_MODE=C
python -m streamlit run app.py
```

초기 데이터는 samples/followup_eval.jsonl의 가상 시나리오 4개, 질문 8개입니다. 짧은 문서의 동작 확인용이므로 일반화 성능을 주장할 규모는 아닙니다. 긴 문서, 정정, 충돌, 의증, OCR 오류, 간접 표현 사례를 추가하고 정답을 검수해야 합니다. 같은 scenario_id가 서로 다른 split에 있으면 실행을 거절합니다. 실제 평가에는 test 사례만 사용합니다.

출력 지표는 답변 가능 여부 정확도, 전체 실행 사례 중 답변 불가능 사례에 답변한 비율, 정답 인용 문자열의 검색 재현율, 응답 시간입니다. 오류 건수도 따로 보고합니다. 답변 가능 여부가 맞아도 답변 내용이 정확하다는 뜻은 아니므로 reference_answer와 result.answer를 사람이 대조해야 합니다. source_chars는 선택한 원문의 글자 수이며 토큰 수가 아닙니다. 자동 의미 채점이나 GPU 학습은 이 스크립트에 포함되지 않습니다.

QLoRA 학습은 테스트 데이터와 시나리오가 겹치지 않는 별도 학습 자료를 준비한 후 수행합니다. 현재 초기 데이터 전체는 test용으로 지정되어 있습니다.

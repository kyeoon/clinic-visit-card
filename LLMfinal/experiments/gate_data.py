"""Validate manual annotations or automatically checked public-label annotations."""
import json
import hashlib
from pathlib import Path
from gate_model import GateDecision, validate_decision


def read_examples(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    seen_ids = set()
    assignments = {}
    for row in rows:
        if row["id"] in seen_ids:
            raise ValueError("중복 사례 ID: " + row["id"])
        seen_ids.add(row["id"])
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError("잘못된 split: " + row["id"])
        if row.get("reviewed") is not True:
            metadata = row.get("validation", {})
            if (metadata.get("method") != "public_label_automatic_v1" or metadata.get("status") != "passed"
                    or metadata.get("human_reviewed") is not False or row.get("reviewed") is not False):
                raise ValueError("사람 검수 또는 공개 정답 기반 자동 검증 자료가 필요합니다: " + row["id"])
            from build_public_gate_data import validate_automatic
            validate_automatic(row)
        if not row.get("scenario_id") or not row.get("document_id") or not row.get("provenance"):
            raise ValueError("시나리오/문서 ID와 출처·사용 조건(provenance)이 필요합니다.")
        if not row.get("question", "").strip() or not row.get("sources"):
            raise ValueError("질문과 원문이 필요합니다.")
        for source in row["sources"]:
            if not source.get("text", "").strip() or not source.get("kind"):
                raise ValueError("원문의 text와 kind가 필요합니다.")
        content = "".join("".join(s["text"].split()) for s in row["sources"])
        digest = hashlib.sha256(content.encode()).hexdigest()
        for key in ("scenario:" + row["scenario_id"], "document:" + row["document_id"], "content:" + digest):
            if assignments.setdefault(key, row["split"]) != row["split"]:
                raise ValueError("같은 문서 또는 시나리오가 split 사이에 중복됩니다: " + row["id"])
        validate_decision(GateDecision.model_validate(row["target"]), len(row["sources"]))
    if not rows:
        raise ValueError("학습 자료가 비어 있습니다.")
    return rows


def messages_for(row):
    return row.get("history", []) + [{"role": "user", "content": row["question"]}]


if __name__ == "__main__":
    import argparse
    from collections import Counter
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    args = parser.parse_args()
    examples = read_examples(args.dataset)
    print(dict(Counter(row["split"] for row in examples)))

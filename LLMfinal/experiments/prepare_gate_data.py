"""Export existing evaluation cases for HUMAN REVIEW; never turn tests into training data."""
import argparse
import json
from pathlib import Path
from chat_backend import sources_for
from retrieval import chunk_sources


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for line in args.dataset.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            case = json.loads(line)
            sources = chunk_sources(sources_for(case["card"]))
            evidence = [f"s{i}" for i, source in enumerate(sources, 1)
                        if any(quote in source["text"] for quote in case["gold_evidence"])]
            row = {"id": case["id"], "scenario_id": case["scenario_id"], "document_id": case["scenario_id"],
                   "split": "test", "reviewed": False, "provenance": str(args.dataset),
                   "question": case["question"], "sources": sources,
                   "target": {"answerable": case["answerable"], "evidence_ids": evidence if case["answerable"] else []}}
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("검토 초안 생성 완료. 질문 의미·정답·출처 사용 조건을 검수한 뒤 reviewed를 변경하세요. 기존 테스트는 test로 유지하세요.")


if __name__ == "__main__":
    run()

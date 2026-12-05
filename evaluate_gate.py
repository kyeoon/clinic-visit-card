"""Evaluate the same HF base with/without an adapter in separate processes."""
import argparse
import json
import os
import time
from pathlib import Path
from gate_data import read_examples, messages_for
from gate_model import predict_gate


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter")
    args = parser.parse_args()
    examples = [r for r in read_examples(args.dataset) if r["split"] == "test"]
    if not examples:
        raise ValueError("검증된 test 자료가 필요합니다.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.output.open("x", encoding="utf-8") as output:
        for case in examples:
            start = time.perf_counter()
            row = {"id": case["id"], "target": case["target"], "adapter": args.adapter,
                   "annotation_method": "human_reviewed" if case.get("reviewed") is True else "public_label_automatic_v1",
                   "base": os.getenv("GATE_BASE_MODEL", "Qwen/Qwen3-4B"),
                   "revision": os.getenv("GATE_REVISION", "main"), "correct": False, "evidence_exact": False}
            try:
                decision = predict_gate(case["sources"], messages_for(case), adapter=args.adapter)
                row.update(result=decision.model_dump(), correct=decision.answerable == case["target"]["answerable"],
                           evidence_exact=set(decision.evidence_ids) == set(case["target"]["evidence_ids"]))
            except Exception as error:
                row["error"] = str(error)
            row["seconds"] = time.perf_counter() - start
            rows.append(row)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(case["id"], "error" if "error" in row else "ok", flush=True)
    negative = [r for r in rows if not r["target"]["answerable"]]
    positive = [r for r in rows if r["target"]["answerable"]]
    print(json.dumps({"cases": len(rows), "errors": sum("error" in r for r in rows),
        "accuracy_including_errors": sum(r["correct"] for r in rows) / len(rows),
        "evidence_exact_answerable": sum(r["evidence_exact"] for r in positive) / len(positive) if positive else None,
        "false_positive_rate": sum(r.get("result", {}).get("answerable") is True for r in negative) / len(negative) if negative else None,
        "false_negative_rate": sum(r.get("result", {}).get("answerable") is False for r in positive) / len(positive) if positive else None}, ensure_ascii=False))


if __name__ == "__main__":
    run()

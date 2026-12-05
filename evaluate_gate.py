"""Evaluate the same HF base with/without an adapter in separate processes."""
import argparse
import json
import os
import time
import hashlib
from pathlib import Path
from gate_data import read_examples, messages_for
from gate_model import predict_gate, prompt_messages


def load_cases(path, dataset_format, split, retrieval):
    if dataset_format == "gate":
        return [r for r in read_examples(path) if r["split"] == split]
    from chat_backend import sources_for
    from retrieval import retrieve
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for case in cases:
        if case["split"] != split:
            continue
        rows.append({"id": case["id"], "question": case["question"],
                     "sources": retrieve(sources_for(case["card"]), case["question"], method=retrieval),
                     "target": {"answerable": case["answerable"]}})
    return rows


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--strategy", choices=["basic", "alignment"], default="basic")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--dataset-format", choices=["gate", "clinical"], default="gate")
    parser.add_argument("--retrieval", choices=["bm25", "dense", "hybrid"], default="bm25")
    args = parser.parse_args()
    examples = load_cases(args.dataset, args.dataset_format, args.split, args.retrieval)
    if not examples:
        raise ValueError("선택한 split에 평가 자료가 없습니다.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.output.open("x", encoding="utf-8") as output:
        for case in examples:
            start = time.perf_counter()
            row = {"id": case["id"], "target": case["target"], "adapter": args.adapter,
                   "annotation_method": ("clinical_regression" if args.dataset_format == "clinical" else
                       "human_reviewed" if case.get("reviewed") is True else "public_label_automatic_v1"),
                   "strategy": args.strategy, "split": args.split, "dataset_format": args.dataset_format,
                   "retrieval": args.retrieval if args.dataset_format == "clinical" else "provided_sources",
                   "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                   "question": case["question"], "sources": case["sources"],
                   "prompt_sha256": hashlib.sha256(json.dumps(prompt_messages(case["sources"], messages_for(case),
                       strategy=args.strategy), ensure_ascii=False).encode()).hexdigest(),
                   "base": os.getenv("GATE_BASE_MODEL", "Qwen/Qwen3-4B"),
                   "revision": os.getenv("GATE_REVISION", "main"), "correct": False, "evidence_exact": False}
            try:
                decision = predict_gate(case["sources"], messages_for(case), adapter=args.adapter, strategy=args.strategy)
                row.update(result=decision.model_dump(), correct=decision.answerable == case["target"]["answerable"],
                           evidence_exact=(set(decision.evidence_ids) == set(case["target"]["evidence_ids"]))
                           if "evidence_ids" in case["target"] else None)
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
        "strategy": args.strategy, "split": args.split, "dataset_format": args.dataset_format,
        "evidence_exact_answerable": sum(bool(r["evidence_exact"]) for r in positive) / len(positive)
            if positive and args.dataset_format == "gate" else None,
        "false_positive_rate": sum(r.get("result", {}).get("answerable") is True for r in negative) / len(negative) if negative else None,
        "false_negative_rate": sum(r.get("result", {}).get("answerable") is False for r in positive) / len(positive) if positive else None}, ensure_ascii=False))


if __name__ == "__main__":
    run()

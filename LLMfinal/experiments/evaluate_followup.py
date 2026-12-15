"""Run A/B/C on identical cases. No LLM is needed for --retrieval-only."""
import argparse
import json
import os
import time
from pathlib import Path
from chat_backend import sources_for
from retrieval import retrieve


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).parent / "samples/followup_eval.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--retrieval", choices=["bm25", "dense", "hybrid"], default=os.getenv("RETRIEVAL_METHOD", "bm25"))
    parser.add_argument("--gate", choices=["ollama", "hf", "adapter"], default=os.getenv("GATE_BACKEND", "ollama"))
    parser.add_argument("--modes", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    parser.add_argument("--prompt-version", choices=["initial", "revised"], default="revised")
    args = parser.parse_args()
    if args.prompt_version == "initial":
        from initial_chat_backend import followup
    else:
        from chat_backend import followup
    cases = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups = {}
    for case in cases:
        previous = groups.setdefault(case["scenario_id"], case["split"])
        if previous != case["split"]:
            raise ValueError("같은 시나리오가 서로 다른 split에 포함되었습니다.")
        all_text = "\n".join(s["text"] for s in sources_for(case["card"]))
        if any(quote not in all_text for quote in case["gold_evidence"]):
            raise ValueError("정답 근거가 원문에 없습니다.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.output.open("x", encoding="utf-8") as output:
        for case in cases:
            if case["split"] != "test":
                continue
            for mode in ("B",) if args.retrieval_only else args.modes:
                trace = {}
                row = {"prompt_version": args.prompt_version, "id": case["id"], "mode": mode, "model": os.getenv("OLLAMA_MODEL", "qwen3:8b"),
                       "expected_answerable": case["answerable"], "reference_answer": case["reference_answer"],
                       "retrieval": args.retrieval, "gate": args.gate,
                       "embedding_model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
                       "gate_base": os.getenv("GATE_BASE_MODEL", "Qwen/Qwen3-4B"),
                       "adapter": os.getenv("GATE_ADAPTER") if args.gate == "adapter" else None}
                start = time.perf_counter()
                try:
                    if args.retrieval_only:
                        sources = retrieve(sources_for(case["card"]), case["question"], method=args.retrieval)
                        trace.update(sources=sources, source_chars=sum(len(s["text"]) for s in sources))
                    else:
                        result = followup(case["card"], [{"role": "user", "content": case["question"]}], mode, trace,
                                          retrieval_method=args.retrieval, gate_backend=args.gate)
                        row.update(result=result, answerability_correct=result["supported"] == case["answerable"],
                                   unsupported_answer=bool(result["supported"] and not case["answerable"]))
                    text = "\n".join(s["text"] for s in trace["sources"])
                    gold = case["gold_evidence"]
                    row["evidence_recall"] = sum(q in text for q in gold) / len(gold) if gold else None
                except Exception as error:
                    row["error"] = str(error)
                row.update(seconds=time.perf_counter() - start, trace=trace)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                rows.append(row)
                print(case["id"], mode, "error" if "error" in row else "ok", flush=True)
    for mode in sorted({r["mode"] for r in rows}):
        selected = [r for r in rows if r["mode"] == mode]
        summary = {"mode": mode, "cases": len(selected), "errors": sum("error" in r for r in selected)}
        for metric in ("answerability_correct", "unsupported_answer", "evidence_recall", "seconds"):
            values = [r[metric] for r in selected if r.get(metric) is not None]
            summary[metric] = sum(values) / len(values) if values else None
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    run()

"""Pair identical gate evaluations and report regressions as well as gains."""
import argparse
import json
from pathlib import Path


def compare(before, after):
    left = {r["id"]: r for r in before}
    right = {r["id"]: r for r in after}
    if len(left) != len(before) or len(right) != len(after) or not left or left.keys() != right.keys():
        raise ValueError("두 결과에 동일하고 중복 없는 사례 ID가 필요합니다.")
    improvements, regressions, persistent_errors = [], [], []
    for key, a in left.items():
        b = right[key]
        for field in ("target", "question", "sources", "dataset_sha256", "dataset_format", "split", "retrieval", "base", "revision"):
            if field not in a or field not in b or a[field] != b[field]:
                raise ValueError(f"비교 조건 불일치: {key} / {field}")
        if not a["correct"] and b["correct"]:
            improvements.append(key)
        elif a["correct"] and not b["correct"]:
            regressions.append(key)
        elif not b["correct"]:
            persistent_errors.append(key)
    return {"cases": len(left), "before_correct": sum(r["correct"] for r in before),
            "after_correct": sum(r["correct"] for r in after),
            "before_errors": sum("error" in r for r in before), "after_errors": sum("error" in r for r in after),
            "improved_ids": improvements, "regressed_ids": regressions, "still_incorrect_ids": persistent_errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    read = lambda path: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(json.dumps(compare(read(args.before), read(args.after)), ensure_ascii=False, indent=2))

"""Public-label KLUE-MRC subset with automatic conversion checks (not human review)."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from gate_model import GateDecision, validate_decision

REVISION = "349481ec73fff722f88e0453ca05c77a447d967c"
BASE = f"https://huggingface.co/datasets/klue/klue/resolve/{REVISION}/"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
EXPECTED_HASHES = {
    "train-00000-of-00001.parquet": "45fcfd50b99aed4cd55c8c5856e42aa4a5139808cc36b36994b3c1991aca93dd",
    "validation-00000-of-00001.parquet": "f576c924f471702a6fa3369d314bea2e47545c56736f371a2adb90ed15913738",
}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize(text):
    return "".join(text.split()).casefold()


def sentence_spans(context):
    spans = []
    start = 0
    for boundary in list(re.finditer(r"(?<=[.!?])\s+|\n+", context)) + [None]:
        end = boundary.start() if boundary else len(context)
        raw = context[start:end]
        left = start + len(raw) - len(raw.lstrip())
        right = end - (len(raw) - len(raw.rstrip()))
        if left < right:
            spans.append((left, right, context[left:right]))
        if boundary:
            start = boundary.end()
    return spans


def assign_groups(records):
    # Connected components prevent title/context aliases from crossing splits.
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    keys = {}
    for i, row in enumerate(records):
        aliases = ["context:" + digest(normalize(row["context"]))]
        if row["title"].strip():
            aliases.append("title:" + row["source"] + ":" + normalize(row["title"]))
        for key in aliases:
            if key in keys:
                parent[find(i)] = find(keys[key])
            else:
                keys[key] = i
    members = {}
    for i in range(len(records)):
        members.setdefault(find(i), []).append(i)
    for group in members.values():
        group_id = "klue:" + digest("|".join(sorted({normalize(records[i]["context"]) for i in group})))
        # Upstream validation is held out; overlapping upstream train is also held out.
        split = "test" if any(records[i]["upstream_split"] == "validation" for i in group) else (
            "validation" if int(digest(group_id)[:8], 16) % 5 == 0 else "train")
        for i in group:
            records[i]["group_id"] = group_id
            records[i]["assigned_split"] = split


def convert(row):
    context = row["context"]
    if not 100 <= len(context) <= 1200:
        raise ValueError("context_length")
    spans = sentence_spans(context)
    evidence = []
    answerable = not row["is_impossible"]
    if answerable:
        # Choose one annotated answer span; review must check whether more evidence is needed.
        for start, answer in zip(row["answers"]["answer_start"], row["answers"]["text"]):
            if answer and context[start:start + len(answer)] == answer:
                evidence = [f"s{i}" for i, (left, right, _) in enumerate(spans, 1)
                            if left < start + len(answer) and right > start]
                break
        if not evidence:
            raise ValueError("invalid_answer_offset")
    target = {"answerable": answerable, "evidence_ids": evidence}
    validate_decision(GateDecision.model_validate(target), len(spans))
    return {"id": row["guid"], "scenario_id": row["group_id"], "document_id": row["group_id"],
        "split": row["assigned_split"], "reviewed": False,
        "provenance": f"KLUE authors (2021), KLUE-MRC; https://huggingface.co/datasets/klue/klue/tree/{REVISION}/mrc; CC BY-SA 4.0; {LICENSE}; adapted: subset, sentence segmentation, evidence IDs, grouped splits",
        "question": row["question"], "sources": [{"kind": "공개 문서 원문", "text": text} for _, _, text in spans],
        "target": target, "annotation": {"title": row["title"], "original_source": row["source"],
            "original_context": context, "original_question": row["question"],
            "original_is_impossible": row["is_impossible"], "dataset_revision": REVISION,
            "upstream_split": row["upstream_split"], "question_type": row["question_type"],
            "original_answers": row["answers"], "label_origin": "KLUE is_impossible and annotated answer offsets",
            "review_note": "원문의 모든 문장을 읽고 판정 및 필요한 근거 문장 집합을 검수하세요. 불가능 사례의 원본 answers는 정답으로 취급하지 않습니다."}}


def validate_automatic(row):
    """Recheck conversion against retained public annotations, never infer new labels."""
    annotation = row.get("annotation", {})
    if annotation.get("dataset_revision") != REVISION:
        raise ValueError("unknown_public_revision")
    context = annotation.get("original_context", "")
    if not 100 <= len(context) <= 1200 or row["question"] != annotation.get("original_question"):
        raise ValueError("changed_context_or_question")
    spans = sentence_spans(context)
    expected_sources = [{"kind": "공개 문서 원문", "text": s[2]} for s in spans]
    if row["sources"] != expected_sources:
        raise ValueError("changed_sources")
    impossible = annotation.get("original_is_impossible")
    if type(impossible) is not bool or row["target"]["answerable"] is not (not impossible):
        raise ValueError("changed_public_label")
    if impossible:
        if annotation.get("question_type") != 3 or row["target"]["evidence_ids"]:
            raise ValueError("invalid_unanswerable_annotation")
        return
    if annotation.get("question_type") != 1:
        raise ValueError("complex_question_type")
    answers = annotation.get("original_answers", {})
    starts, texts = answers.get("answer_start", []), answers.get("text", [])
    if not starts or len(starts) != len(texts):
        raise ValueError("missing_answer_offsets")
    sentence_ids = set()
    for start, answer in zip(starts, texts):
        if type(start) is not int or start < 0 or not answer or context[start:start + len(answer)] != answer:
            raise ValueError("invalid_answer_offset")
        hits = [f"s{i}" for i, (left, right, _) in enumerate(spans, 1)
                if left <= start and right >= start + len(answer)]
        if len(hits) != 1:
            raise ValueError("answer_crosses_sentences")
        sentence_ids.update(hits)
    if len(sentence_ids) != 1:
        raise ValueError("ambiguous_evidence_sentences")
    if row["target"]["evidence_ids"] != sorted(sentence_ids):
        raise ValueError("changed_evidence_ids")


def write_review(rows, output):
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c").replace("&", "\\u0026")
    template = Path(__file__).with_name("gate_review_template.html").read_text(encoding="utf-8")
    output.write_text(template.replace("__DATA__", payload), encoding="utf-8")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/public_sources/klue"))
    parser.add_argument("--output", type=Path, default=Path("data/klue_gate_auto_v1"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--review-ui", action="store_true", help="선택적으로 검토 화면도 생성")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("기존 검수 파일을 보호하기 위해 새 출력 경로가 필요합니다.")
    import pyarrow.parquet as pq
    records, hashes = [], {}
    for upstream in ("train", "validation"):
        filename = f"{upstream}-00000-of-00001.parquet"
        path = args.cache / filename
        if not path.exists():
            if args.offline:
                raise ValueError("캐시 파일 없음: " + str(path))
            from urllib.request import urlopen
            args.cache.mkdir(parents=True, exist_ok=True)
            with urlopen(BASE + "mrc/" + filename, timeout=120) as response:
                content = response.read()
            temporary = path.with_suffix(".download")
            temporary.write_bytes(content)
            temporary.replace(path)
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[filename] != EXPECTED_HASHES[filename]:
            raise ValueError("고정 버전의 원문 해시와 다릅니다: " + str(path))
        records.extend({**r, "upstream_split": upstream} for r in pq.read_table(path).to_pylist())
    assign_groups(records)
    pools, rejected, excluded = {}, Counter(), []
    for row in records:
        # Do not recycle upstream training rows into the held-out test selection.
        if row["assigned_split"] == "test" and row["upstream_split"] != "validation":
            continue
        try:
            example = convert(row)
            validate_automatic(example)
            example["validation"] = {"method": "public_label_automatic_v1", "status": "passed",
                                     "human_reviewed": False}
        except ValueError as error:
            rejected[str(error)] += 1
            excluded.append({"id": row["guid"], "split": row["assigned_split"], "reason": str(error)})
            continue
        pools.setdefault((example["split"], example["target"]["answerable"]), []).append(example)
    selected = []
    for split, count in (("train", 200), ("validation", 40), ("test", 40)):
        for answerable in (True, False):
            pool = sorted(pools.get((split, answerable), []), key=lambda r: digest("42:" + r["id"]))
            # A cap avoids a small number of documents dominating the starter set.
            per_document, chosen = Counter(), []
            for row in pool:
                if per_document[row["document_id"]] < 2:
                    chosen.append(row)
                    per_document[row["document_id"]] += 1
                if len(chosen) == count // 2:
                    break
            if len(chosen) != count // 2:
                raise ValueError("후보 수 부족: " + split)
            selected.extend(chosen)
    args.output.mkdir(parents=True)
    candidates = args.output / "automatic.jsonl"
    candidates.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf-8", newline="\r\n")
    if args.review_ui:
        write_review(selected, args.output / "review.html")
    (args.output / "excluded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in excluded), encoding="utf-8")
    from gate_data import read_examples
    read_examples(candidates)
    manifest = {"dataset": "KLUE-MRC", "revision": REVISION, "license": "CC-BY-SA-4.0", "license_url": LICENSE,
        "upstream_sha256": hashes, "candidate_sha256": hashlib.sha256(candidates.read_bytes()).hexdigest(),
        "counts": {split: {"answerable": sum(r["split"] == split and r["target"]["answerable"] for r in selected),
            "unanswerable": sum(r["split"] == split and not r["target"]["answerable"] for r in selected)} for split in ("train", "validation", "test")},
        "excluded": dict(rejected), "reviewed": 0, "automatically_validated": len(selected),
        "validation_policy": "public_label_automatic_v1", "medical_dataset": False,
        "notes": "Public benchmark subset, not official KLUE score. No LLM-generated questions or documents. Existing clinical tests not used. 1200-character cap is not a token-length guarantee."}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "ATTRIBUTION.md").write_text(
        "# KLUE-MRC adapted subset\n\nSource: KLUE authors, 2021. https://github.com/KLUE-benchmark/KLUE\n"
        f"Dataset revision: {REVISION}\nhttps://huggingface.co/datasets/klue/klue\n\n"
        f"Original and adapted data: CC BY-SA 4.0 ({LICENSE}). Preserve attribution and this license when sharing adapted data.\n\n"
        "Changes: selected subset; grouped train/validation/test splits; segmented passages; answer offsets mapped to candidate evidence sentence IDs. Questions and passage wording unchanged. Not endorsed by KLUE authors.\n"
        "Public-label automatic checks only; no local human review. General Korean reading comprehension, not medical diagnoses or treatment recommendations.\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()

"""Self-contained, escaped HTML for offline reading and browser printing."""
from html import escape


def export_html(card):
    def text(value):
        return escape(str(value or ""))

    parts = ["<!doctype html><html lang='ko'><meta charset='utf-8'>",
             "<title>진료실에 가져가는 한 장</title><style>body{font-family:sans-serif;max-width:800px;margin:32px auto;padding:20px;line-height:1.7}pre{white-space:pre-wrap;font:inherit}section{border-bottom:1px solid #ccc;padding:12px 0}small{color:#555}@media print{body{margin:0}section{break-inside:avoid}}</style><body>",
             "<h1>진료실에 가져가는 한 장</h1>",
             f"<h2>{text(card.get('title', '진료 카드'))}</h2>",
             "<h2>진료실에서 말할 내용</h2>", f"<pre>{text(card.get('memo'))}</pre>",
             "<h2>의료진에게 물어볼 질문</h2>"]
    for question in card.get("questions", []):
        state = "해결 완료 · 사용자 표시" if question.get("resolved") else "의료진에게 확인할 질문"
        parts.extend([f"<section><strong>{text(question['text'])}</strong><p>{state}</p>",
                      f"<small>진료 때 들은 답 · 사용자 작성 메모</small><pre>{text(question.get('answer_note')) or '작성한 메모 없음'}</pre>"])
        if question.get("evidence"):
            parts.append(f"<small>의료 문서 근거 원문</small><pre>{text(question['evidence'])}</pre>")
        parts.append("</section>")
    if card.get("document"):
        parts.append(f"<h2>진료 후 문서 · 추출 및 수정한 텍스트</h2><pre>{text(card['document'])}</pre>")
    for finding in card.get("guidance", {}).get("findings", []):
        parts.append(f"<section><small>AI의 문서 설명</small><p>{text(finding['explanation'])}</p><small>근거 원문</small><pre>{text(finding['evidence'])}</pre></section>")
    parts.append("<p><small>환자 진술과 사용자 메모, 의료 문서, AI 설명을 구분하여 정리한 진료 준비 자료입니다.</small></p></body></html>")
    return "\n".join(parts)

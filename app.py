from uuid import uuid4
from pathlib import Path
from copy import deepcopy
import re

import streamlit as st

from analysis_backend import analyze_conversation, has_memo_instruction_echo, load_sample, match_document, memo_lines
from ocr_backend import read_image
from shared_chat import read_shared_chat
from storage import load_card, save_card, list_cards
from card_export import export_html
from analysis_backend import suggest_document_questions


st.set_page_config(page_title="진료실에 가져가는 한 장", layout="centered")
st.title("진료실에 가져가는 한 장")
live = st.sidebar.radio("분석 방식", ["샘플 데모", "실제 모델"]) == "실제 모델"
st.caption("실제 모델 분석" if live else "샘플 데모 · 고정된 가상 사례")
sample = load_sample()

if "card" not in st.session_state:
    st.session_state.card = load_card()


def persist(card):
    save_card(card)
    st.session_state.card = card
    st.session_state.new_card = False
    st.session_state.pending_card_id = card["id"]
    st.rerun()


def start_card(conversation=""):
    st.session_state.card_picker = None
    st.session_state.new_card = True
    st.session_state.conversation = conversation


def open_saved_conversation(card):
    start_card(card["conversation"])


def select_card():
    card_id = st.session_state.card_picker
    if card_id is None:
        return
    st.session_state.card = load_card(card_id)
    st.session_state.new_card = False


if "pending_card_id" in st.session_state:
    st.session_state.card_picker = st.session_state.pop("pending_card_id")
saved_cards = list_cards()
if saved_cards:
    titles = {item["id"]: item.get("title") or "저장된 카드 " + item["id"][:8] for item in saved_cards}
    if "card_picker" not in st.session_state:
        st.session_state.card_picker = st.session_state.card["id"]
    st.sidebar.selectbox(
        "보관한 카드", list(titles), index=None,
        placeholder="열 카드 선택", format_func=titles.__getitem__,
        key="card_picker", on_change=select_card,
    )
st.sidebar.button("새 카드 만들기", on_click=start_card)
card = None if st.session_state.get("new_card") else deepcopy(st.session_state.card)
if card is None:
    st.caption("새 카드는 별도로 보관됩니다. 기존 카드와 문서는 유지됩니다.")
    title = st.text_input("카드 이름", placeholder="예: 오른쪽 손목 진료", key="new_card_title")
    if st.button("가상 상담 불러오기"):
        st.session_state.conversation = sample["conversation"]
    if live:
        with st.expander("ChatGPT 공유 링크로 상담 가져오기"):
            share_url = st.text_input("공유 링크", placeholder="https://chatgpt.com/share/…")
            if st.button("대화 가져오기"):
                try:
                    with st.spinner("공유 대화를 읽고 있습니다"):
                        conversation = read_shared_chat(share_url)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.session_state.conversation = conversation
                    st.success("가져온 대화의 화자와 순서를 확인한 뒤 카드를 만들어 주세요.")
    conversation = st.text_area("상담 기록", key="conversation", height=230)
    if st.button("진료 준비 카드 만들기", type="primary"):
        try:
            with st.spinner("상담을 정리하고 있습니다"):
                memo, questions = analyze_conversation(conversation, live=live)
        except Exception as error:
            st.error(str(error))
        else:
            persist({
                "id": str(uuid4()), "title": title.strip() or "진료 카드 " + str(uuid4())[:8], "conversation": conversation,
                "memo": memo, "document": None,
                "questions": [
                    {"id": str(uuid4()), "text": question, "evidence": None, "confirmed": False}
                    for question in questions
                ],
            })
else:
    st.subheader(card.get("title", "저장된 진료 카드"))
    with st.expander("카드 이름 수정"):
        with st.form("title_" + card["id"]):
            edited_title = st.text_input("카드 이름", value=card.get("title", "진료 카드"))
            if st.form_submit_button("이름 저장"):
                if edited_title.strip():
                    card["title"] = edited_title.strip()
                    persist(card)
                st.error("카드 이름을 입력해 주세요.")
    st.download_button("카드 내보내기 · 인쇄용 HTML", export_html(card), file_name="clinic-card-" + card["id"][:8] + ".html", mime="text/html")
    st.caption("다운로드한 파일을 브라우저에서 열면 인쇄하거나 PDF로 저장할 수 있습니다.")
    if has_memo_instruction_echo(card["memo"]):
        st.warning("저장된 메모에 증상 대신 분석 안내 문구가 들어 있습니다. 상담 원문을 다시 분석해 주세요.")
        if live:
            st.button("저장된 상담으로 카드 다시 만들기", on_click=open_saved_conversation, args=(card,))
        else:
            st.caption("사이드바에서 실제 모델을 선택하면 저장된 상담을 다시 분석할 수 있습니다.")
    with st.expander("가져온 상담 원문"):
        st.text(card["conversation"])
    st.subheader("진료실에서 말할 내용")
    lines = memo_lines(card["memo"])
    if lines:
        escaped = [re.sub(r"([\\`*_{}\[\]()<>#+.!|~&-])", r"\\\1", line) for line in lines]
        st.markdown("\n".join(f"- {line}" for line in escaped))
    with st.expander("메모 수정"):
        with st.form("memo_" + card["id"]):
            memo = st.text_area("말하기 메모", value="\n".join(lines), help="한 줄에 한 항목씩 작성해 주세요.")
            if st.form_submit_button("메모 저장"):
                edited = memo_lines(memo)
                if edited:
                    card["memo"] = "\n".join(edited)
                    persist(card)
                st.error("메모를 입력해 주세요.")

    st.subheader("의료진에게 물어볼 질문")
    if not card["questions"]:
        st.info("상담에서 환자가 직접 물어본 질문이 없습니다. 궁금한 점은 아래에서 추가할 수 있습니다.")
    for question in card["questions"]:
        with st.container(border=True):
            st.write(question["text"])
            status = "문서 근거 없음"
            if question["evidence"]:
                status = "사용자 확인 완료" if question["confirmed"] else "문서에 근거 있음"
                with st.expander("근거 원문 보기"):
                    st.text(question["evidence"])
                    if question.get("explanation"):
                        st.write(question["explanation"])
                label = "확인 취소" if question["confirmed"] else "확인 완료로 표시"
                if st.button(label, key="confirm_" + question["id"]):
                    question["confirmed"] = not question["confirmed"]
                    persist(card)
            st.caption("해결 완료 · 사용자 표시" if question.get("resolved") else "의료진에게 확인할 질문")
            if question.get("evidence"):
                st.caption(status)
            with st.form("answer_" + question["id"]):
                answer_note = st.text_area("진료 때 들은 답 메모", value=question.get("answer_note", ""), help="사용자가 직접 작성한 기록입니다. 의료 문서 원문과 구분하여 보관합니다.")
                resolved = st.checkbox("해결 완료", value=question.get("resolved", False))
                if st.form_submit_button("답변 메모와 상태 저장"):
                    question.update(answer_note=answer_note.strip(), resolved=resolved)
                    persist(card)
            with st.form("edit_" + question["id"]):
                edited = st.text_input("질문 수정", value=question["text"])
                if st.form_submit_button("질문 저장"):
                    if edited.strip():
                        if edited.strip() != question["text"]:
                            question.update(text=edited.strip(), evidence=None, confirmed=False, explanation=None, resolved=False)
                        persist(card)
                    st.error("질문을 입력해 주세요.")

    with st.form("new_question_" + card["id"], clear_on_submit=True):
        new_question = st.text_input("다음 진료에서 물어볼 질문 추가")
        if st.form_submit_button("추가"):
            if new_question.strip():
                card["questions"].append({
                    "id": str(uuid4()), "text": new_question.strip(),
                    "evidence": None, "confirmed": False,
                })
                persist(card)
            st.error("질문을 입력해 주세요.")

    st.subheader("진료 후 문서")
    if live:
        upload = st.file_uploader("진료 안내문 사진", type=["png", "jpg", "jpeg"], key="upload_" + card["id"])
        photo = upload.getvalue() if upload is not None else None
        if photo is None and st.checkbox("검증용 가상 안내문 사진 사용"):
            photo = (Path(__file__).parent / "samples" / "demo_notice.png").read_bytes()
        if photo is not None:
            st.image(photo, caption="OCR 결과와 원본을 대조해 주세요.")
            if st.button("사진에서 글자 읽기"):
                try:
                    with st.spinner("OCR 최초 실행에는 모델 다운로드 시간이 필요합니다"):
                        st.session_state["document_draft_" + card["id"]] = read_image(photo)
                except Exception as error:
                    st.error(f"OCR 처리 실패 · {error}")
        document = st.text_area("문서 내용 확인 및 수정", key="document_draft_" + card["id"], value=card.get("document") or "", height=180)
        if st.button("이 문서로 질문 분석 및 저장", type="primary"):
            try:
                with st.spinner("질문의 근거를 확인하고 있습니다"):
                    answers = match_document(document, card["questions"])
            except Exception as error:
                st.error(f"문서 분석 실패 · {error}")
            else:
                card["document"] = document
                card.pop("guidance", None)
                for question in card["questions"]:
                    answer = answers.get(question["id"])
                    question.update(
                        evidence=answer.evidence if answer else None,
                        explanation=answer.explanation if answer else None,
                        confirmed=False,
                    )
                persist(card)
    if card["document"]:
        st.text(card["document"])
        if live and st.button("문서 설명과 후속 질문 추천"):
            try:
                with st.spinner("진단명과 소견을 확인하고 질문을 준비합니다"):
                    guidance = suggest_document_questions(card["document"], card["questions"])
            except Exception as error:
                st.error(str(error))
            else:
                card["guidance"] = guidance.model_dump()
                persist(card)
        guidance = card.get("guidance")
        if guidance:
            st.subheader("문서에 기록된 내용")
            for finding in guidance["findings"]:
                st.write(finding["explanation"])
                with st.expander("근거 원문"):
                    st.text(finding["evidence"])
            st.subheader("의료진에게 확인할 질문 후보")
            st.caption("필요한 질문을 선택해 목록에 추가하세요.")
            if not guidance["suggestions"]:
                st.info("추가로 추천할 질문을 찾지 못했습니다.")
            for index, suggestion in enumerate(guidance["suggestions"]):
                with st.container(border=True):
                    st.write(suggestion["text"])
                    st.caption(suggestion["reason"])
                    with st.expander("관련 문서 원문"):
                        st.text(suggestion["evidence"])
                    added = any(q["text"] == suggestion["text"] for q in card["questions"])
                    if st.button("추가됨" if added else "질문에 추가", key=f"suggestion_{card['id']}_{index}", disabled=added):
                        card["questions"].append({
                            "id": str(uuid4()), "text": suggestion["text"],
                            "evidence": None, "confirmed": False,
                            "suggestion_source": suggestion["evidence"],
                        })
                        persist(card)
    if not live and st.button("가상 안내문 불러오기 · 질문 연결"):
        card["document"] = sample["document"]
        for question in card["questions"]:
            question.update(evidence=None, explanation=None, confirmed=False)
            if question["text"] == sample["questions"][0]:
                question["evidence"] = sample["evidence"]
        persist(card)
    st.caption("샘플 질문과 정확히 일치하는 재방문 질문에 준비된 근거가 연결됩니다.")

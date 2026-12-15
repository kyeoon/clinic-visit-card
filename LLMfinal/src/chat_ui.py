"""Streamlit chat flows, kept separate from the existing card editor."""
from uuid import uuid4
import logging
import streamlit as st
from src.analysis_backend import analyze_conversation, ModelAnswerError
from src.chat_backend import interview, followup, transcript
from src.shared_chat import read_shared_chat
from src.storage import save_card, session_db
from src.drafts_ui import checkpoint_draft


def pending_controls(messages, key, save):
    """Edit only the unanswered turn, discarding cached interpretation of that turn."""
    editing_key = "pending_edit_" + key
    if st.button("마지막 입력 수정", key="edit_pending_" + key):
        st.session_state[editing_key] = True
        st.session_state["pending_text_" + key] = messages[-1]["content"]
    if st.button("마지막 입력 취소", key="cancel_pending_" + key):
        messages.pop()
        st.session_state.pop(editing_key, None)
        st.session_state.pop("chat_error", None)
        save()
        st.rerun()
    if st.session_state.get(editing_key):
        with st.form("edit_pending_form_" + key):
            edited = st.text_area("마지막 입력 내용", key="pending_text_" + key, max_chars=2000)
            if st.form_submit_button("수정 내용 저장"):
                if not edited.strip():
                    st.error("내용을 입력하거나 마지막 입력을 취소해 주세요.")
                else:
                    messages[-1] = {"role": "user", "content": edited.strip()}
                    st.session_state.pop(editing_key, None)
                    st.session_state.pop("chat_error", None)
                    save()
                    st.rerun()


def render_interview(title, persist):
    if st.session_state.pop("clear_interview_text", False):
        st.session_state.interview_text = ""
    messages = st.session_state.setdefault("interview_messages", [])
    checkpoint_draft()
    st.caption("진료 때 전달할 증상과 궁금한 점을 정리하는 상담입니다. 진단이나 처방을 제공하지 않습니다.")
    if not messages:
        st.info("어떤 불편함 때문에 진료를 준비하고 계신가요? 증상을 말씀하시거나 ChatGPT 공유 링크를 붙여넣어 주세요.")
    for message in messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    if error := st.session_state.pop("chat_error", None):
        st.error(error)
    pending = bool(messages and messages[-1]["role"] == "user")
    text = st.text_area("증상이나 궁금한 점", placeholder="증상을 입력하거나 https://chatgpt.com/share/… 링크 붙여넣기",
                        max_chars=2000, height=80, key="interview_text", on_change=checkpoint_draft, disabled=pending)
    send = st.button("상담 보내기", disabled=pending)
    retry = st.button("상담 답변 다시 받기") if pending else False
    if pending:
        pending_controls(messages, "interview", checkpoint_draft)
    if send and text.strip().lower().startswith(("https://chatgpt.com/share", "http://chatgpt.com/share")):
        try:
            with st.spinner("공유 대화를 읽고 있습니다"):
                st.session_state.conversation = read_shared_chat(text)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state.imported_share = True
            st.session_state.pop("conversation_input", None)
            st.session_state.clear_interview_text = True
            checkpoint_draft()
            st.rerun()
        return
    if send and text.strip():
        messages.append({"role": "user", "content": text.strip()})
        st.session_state.clear_interview_text = True
        checkpoint_draft()
    if (send and text.strip()) or retry:
        try:
            with st.spinner("다음으로 확인할 내용을 정리합니다"):
                answer = interview(messages)
        except Exception as error:
            logging.getLogger(__name__).exception("Interview response failed")
            detail = str(error) if isinstance(error, ModelAnswerError) else "상담 답변을 가져오지 못했습니다. 다시 시도해 주세요."
            st.session_state.chat_error = f"{detail} 입력한 상담 내용은 유지됩니다."
            st.rerun()
        else:
            messages.append({"role": "assistant", "content": answer})
            checkpoint_draft()
            st.rerun()
    if messages and st.button("이 상담으로 진료 카드 만들기", type="primary"):
        conversation = transcript(messages)
        try:
            with st.spinner("환자 발화를 검증하고 카드를 만듭니다"):
                memo, questions = analyze_conversation(conversation, live=True)
        except Exception as error:
            st.error(str(error))
        else:
            persist({"id": str(uuid4()), "title": title.strip() or "진료 준비 상담", "conversation": conversation,
                     "memo": memo, "document": None, "interview_messages": list(messages),
                     "questions": [{"id": str(uuid4()), "text": q, "evidence": None, "confirmed": False} for q in questions]})
    if session_db.get() is not None:
        st.caption("이 탭에서만 상담을 이어갈 수 있습니다. 새로고침 전에 카드를 내려받아 주세요.")
    else:
        st.caption("상담은 임시 저장됩니다. 입력 중인 글은 입력창 밖을 누르면 저장됩니다. 새로고침 후 ‘작성 중인 상담 이어서 하기’에서 복원할 수 있습니다.")


def add_followup_question(card, question, index, persist):
    added = any(q["text"] == question for q in card["questions"])
    if st.button(
        "질문 목록에 추가됨" if added else "의료진에게 물어볼 질문에 추가",
        key=f"chat_add_{card['id']}_{index}",
        disabled=added,
    ):
        card["questions"].append({"id": str(uuid4()), "text": question, "evidence": None, "confirmed": False})
        persist(card)


def render_followup(card, persist):
    st.subheader("기록을 바탕으로 질문하기")
    st.caption("이 카드의 환자 발화, 저장 문서, 직접 작성한 진료 답변 메모를 참고합니다. AI 답변은 의료진 확인 완료로 처리되지 않습니다.")
    if not card.get("document"):
        st.info("진료 후 문서를 저장하면 문서 내용도 함께 참고할 수 있습니다.")
    messages = card.setdefault("followup_messages", [])
    for index, message in enumerate(messages):
        is_reply = message["role"] == "assistant"
        supported = message.get("supported")
        with st.chat_message(message["role"]):
            if is_reply and supported is True and message.get("citations"):
                st.success("답변 가능 · 저장 자료에서 근거 확인")
            elif is_reply and supported is False:
                st.info("답변 보류 · 저장 자료에서 확인할 수 없음")
            st.write(message["content"])
            if is_reply:
                for citation in message.get("citations", []):
                    st.caption("근거 원문 · " + citation["kind"])
                    st.text(citation["evidence"])
                if supported is False and index > 0 and messages[index - 1]["role"] == "user":
                    add_followup_question(card, messages[index - 1]["content"], index - 1, persist)
                st.caption("답변 당시 저장 자료 기준입니다. 문서가 바뀌면 다시 질문해 주세요.")
        if message["role"] == "user":
            next_message = messages[index + 1] if index + 1 < len(messages) else None
            if not (next_message and next_message["role"] == "assistant" and next_message.get("supported") is False):
                add_followup_question(card, message["content"], index, persist)
    if error := st.session_state.pop("chat_error", None):
        st.error(error)
    pending = bool(messages and messages[-1]["role"] == "user")
    with st.form("followup_" + card["id"], clear_on_submit=True):
        text = st.text_area("기록에 대해 궁금한 점", max_chars=2000, height=80)
        send = st.form_submit_button("질문 보내기", disabled=pending)
    retry = st.button("후속 답변 다시 받기", key="retry_" + card["id"]) if pending else False
    if pending:
        def save_pending():
            save_card(card)
            st.session_state.card = card
        pending_controls(messages, "followup_" + card["id"], save_pending)
    if send and text.strip():
        messages.append({"role": "user", "content": text.strip()})
    if (send and text.strip()) or retry:
        save_card(card)
        st.session_state.card = card
        try:
            with st.spinner("저장 자료와 답변 근거를 확인합니다"):
                result = followup(card, [{"role": m["role"], "content": m["content"]} for m in messages])
        except Exception as error:
            logging.getLogger(__name__).exception("Follow-up response failed")
            detail = str(error) if isinstance(error, ModelAnswerError) else "후속 답변을 가져오지 못했습니다. 다시 시도해 주세요."
            st.session_state.chat_error = f"{detail} 입력한 질문은 저장되었습니다."
            st.rerun()
        else:
            messages.append({"role": "assistant", "content": result["answer"], "citations": result["citations"], "supported": result["supported"]})
            persist(card)

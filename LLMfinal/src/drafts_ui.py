"""Durable drafts for this local, single-user card archive."""
from uuid import uuid4
import streamlit as st
from src.storage import save_draft, delete_draft


def checkpoint_draft():
    state = st.session_state
    draft = {
        "id": state.setdefault("interview_draft_id", str(uuid4())),
        "title": state.get("new_card_title_input", state.get("new_card_title", "")),
        "messages": state.get("interview_messages", []),
        "conversation": state.get("conversation_input", state.get("conversation", "")),
        "input": "" if state.get("clear_interview_text") else state.get("interview_text", ""),
        "imported_share": state.get("imported_share", False),
    }
    if any(draft[key] for key in ("title", "messages", "conversation", "input")):
        save_draft(draft)
    else:
        delete_draft(draft["id"])


def resume_draft(draft):
    if st.session_state.get("new_card"):
        checkpoint_draft()
    st.session_state.update(
        interview_draft_id=draft["id"], interview_messages=draft["messages"],
        new_card_title=draft["title"], new_card_title_input=draft["title"],
        conversation=draft["conversation"], conversation_input=draft["conversation"],
        interview_text=draft.get("input", ""), imported_share=draft.get("imported_share", False),
        new_card=True, card_picker=None, active_page="상담", active_editor=None,
    )
    for key in ("chat_error", "clear_interview_text", "pending_edit_interview"):
        st.session_state.pop(key, None)

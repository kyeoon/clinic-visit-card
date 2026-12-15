import os
from pathlib import Path
from src.openrouter_backend import MODEL, openrouter_key, fallback_key
from uuid import uuid4
from src.preview import render_preview, check_model
from copy import deepcopy
import re
from html import escape

import streamlit as st

from src.analysis_backend import analyze_conversation, has_memo_instruction_echo, match_document, memo_lines
from src.ocr_backend import read_image
from src.storage import session_db, load_card, save_card, list_cards, list_drafts, delete_draft, store_document
from src.drafts_ui import checkpoint_draft, resume_draft
from src.card_export import export_html
from src.chat_ui import render_interview, render_followup
from src.analysis_backend import suggest_document_questions


st.set_page_config(page_title="진료실에 가져가는 한 장", layout="centered")
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] :is(h1, h2, h3, p, li, label, button, input, textarea, summary, [role="option"], [role="combobox"]) {
        font-family: "Malgun Gothic", "맑은 고딕", "Apple SD Gothic Neo",
            "Noto Sans KR", system-ui, sans-serif;
    }
    [data-testid="stMain"] { --card-width: 720px; }
    .stMainBlockContainer, section[data-testid="stMain"] .block-container {
        max-width: var(--card-width, 720px);
        padding-inline: clamp(1rem, 4vw, 2rem);
        padding-top: 3rem;
        padding-bottom: 5rem;
    }
    [data-testid="stMain"] h1.service-brand {
        display: flex;
        align-items: center;
        gap: .65rem;
        color: #172E2B;
        font-size: clamp(1.35rem, 3.5vw, 1.65rem);
        padding-block: .3rem;
        line-height: 1.35;
        font-weight: 750;
        letter-spacing: -.035em;
    }
    .service-brand strong { color: #12665C; }
    .service-brand svg {
        flex: 0 0 auto;
        width: 1.9rem;
        height: 1.9rem;
        padding: .45rem;
        border-radius: .65rem;
        background: #E2F2EB;
        color: #12665C;
    }
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3 { font-size: clamp(1.2rem, 3vw, 1.35rem); line-height: 1.35; padding-block: .45rem .2rem; }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] li {
        font-size: 1rem;
        line-height: 1.55;
        overflow-wrap: anywhere;
    }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] li + li { margin-top: .2rem; }
    [data-testid="stMain"] :is([data-testid="stExpander"] details, [data-testid="stForm"]) {
        border: 0;
        border-radius: 0;
    }
    [data-testid="stMain"] [data-testid="stForm"] { padding: 0; }
    [data-testid="stMain"] [data-testid="stExpander"] summary { padding: .65rem .15rem; }
    [data-testid="stMain"] [data-testid="stExpander"] summary:hover { color: #325B4D; }
    [data-testid="stMain"] button[kind="primary"] {
        background: #DFEEE5;
        border-color: #BBD3C4;
        color: #23483A;
    }
    [data-testid="stMain"] button[kind="primary"]:hover {
        background: #CFE4D8;
        color: #18362B;
    }
    [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: .6rem; }
    [data-testid="stMain"] [data-testid="stChatMessage"] { padding-block: .5rem; }
    [data-testid="stMain"] hr { margin-block: .55rem; }
    [data-testid="stMain"] :is(button, label, summary) p { font-size: .95rem !important; }
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p { font-size: .875rem; line-height: 1.45; }
    @media (max-width: 640px) {
        [data-testid="stMain"] [data-testid="stChatMessage"] { padding-inline: .5rem; }
        [data-testid="stMain"] button { min-height: 2.75rem; }
    }
    [data-testid="stAppViewContainer"] :is(input, textarea, [role="combobox"]) {
        font-size: 1rem;
    }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p.question-text {
        font-size: clamp(1.05rem, 2.6vw, 1.125rem);
        font-weight: 700;
        line-height: 1.5;
        color: #172E2B;
        white-space: pre-wrap;
    }
    [data-testid="stAppViewContainer"], [data-testid="stMain"], .main { background: #FFFFFF; }
    .stMainBlockContainer, [data-testid="stMain"] .block-container, .main .block-container {
        background: #FCFBF8;
        min-height: 100vh;
        height: auto;
        flex-shrink: 0;
    }
    [data-testid="stVerticalBlock"]:has(> :is(.element-container, .stElementContainer) .bottom-nav-marker) {
        position: fixed;
        bottom: 0;
        left: 50%;
        transform: translateX(-50%);
        width: min(100%, var(--card-width, 720px));
        z-index: 20;
        background: #FCFBF8;
        border-top: 1px solid #DFEEE5;
        padding: .4rem .75rem calc(.4rem + env(safe-area-inset-bottom));
    }
    :is(.element-container, .stElementContainer):has(.bottom-nav-marker) { display: none; }
    [data-testid="stVerticalBlock"]:has(> :is(.element-container, .stElementContainer) .bottom-nav-marker)
        [data-testid="stHorizontalBlock"] { flex-wrap: nowrap; gap: .4rem; }
    [data-testid="stVerticalBlock"]:has(> :is(.element-container, .stElementContainer) .bottom-nav-marker)
        :is([data-testid="stColumn"], [data-testid="column"]) { flex: 1 1 0; min-width: 0; width: 0; }
    [data-testid="stExpander"] summary { padding: .25rem .15rem !important; min-height: 2rem; }
    [data-testid="stVerticalBlock"]:has(> :is(.element-container, .stElementContainer) [data-testid="stExpander"]) {
        gap: .65rem;
    }
    :is(.element-container, .stElementContainer):has(.title-edit-marker) { display: none; }
    :is(.element-container, .stElementContainer):has(.title-edit-marker)
        + :is(.element-container, .stElementContainer) button {
        background: transparent;
        border-color: transparent;
        color: #326653;
    }
    /* Scale the original 640px desktop layout once, including its fixed navigation. */
    @media (min-width: 768px) {
        [data-testid="stMain"] { --card-width: 640px; }
        .stMainBlockContainer, section[data-testid="stMain"] .block-container {
            zoom: .7;
            min-height: calc(100vh / .7);
            padding: 4.75rem 1.75rem 7rem;
        }
        [data-testid="stMain"] h1.service-brand { font-size: 2rem; }
        [data-testid="stMain"] :is(h2, h3) { font-size: 1.65rem; }
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] :is(p, li) {
            font-size: 1.28rem;
            line-height: 1.75;
        }
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] p.question-text {
            font-size: 1.5rem;
            line-height: 1.5;
        }
        [data-testid="stMain"] :is(button, label, summary) p { font-size: 1.12rem !important; }
        [data-testid="stMain"] :is(input, textarea, [role="combobox"]) { font-size: 1.12rem; }
        [data-testid="stMain"] [data-testid="stCaptionContainer"] p { font-size: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <h1 class="service-brand">
      <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor"
           stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
        <rect x="4" y="3" width="16" height="18" rx="3"/>
        <path d="M8 9h8M8 13h8M8 17h5"/>
      </svg>
      <span>진료실에 가져가는 <strong>한 장</strong></span>
    </h1>
    """,
    unsafe_allow_html=True,
)
openrouter_key.set(None)
fallback_key.set(None)
with st.expander("설정 · 실행 환경"):
    mode = st.radio("실행 환경", ["실제 AI 상담", "오프라인 체험"], horizontal=True, key="mode")
    preview = mode == "오프라인 체험"
    if not preview:
        configured_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not configured_key and any((base / ".streamlit/secrets.toml").is_file()
                                      for base in (Path.cwd(), Path.home())):
            configured_key = st.secrets.get("OPENROUTER_API_KEY", "").strip()
        if not configured_key:
            configured_key = st.text_input("OpenRouter API 키 (선택)", type="password",
                                           key="openrouter_input", placeholder="이 세션에서만 사용").strip()
        if configured_key and st.checkbox("Ollama 연결 실패 시 OpenRouter 무료 모델 사용", value=True):
            fallback_key.set(configured_key)
        if st.button("Ollama 모델 확인"):
            available, detail = check_model()
            (st.success if available else st.warning)(detail)
if fallback_key.get():
    st.caption(f"Ollama 연결 실패 시 상담·문서 내용이 OpenRouter 및 선택된 무료 모델 제공업체로 전송됩니다. 가상 사례를 사용해 주세요. {MODEL}은 요청마다 모델이 달라질 수 있습니다.")
st.session_state.setdefault("active_editor", None)
st.session_state.setdefault("active_page", "상담")
if not preview and "card" not in st.session_state:
    st.session_state.card = load_card()


def persist(card):
    if preview:
        st.session_state.preview_card = card
        st.session_state.active_editor = None
        st.rerun()
    save_card(card)
    st.session_state.card = card
    st.session_state.active_editor = None
    st.session_state.new_card = False
    st.session_state.pending_card_id = card["id"]
    st.rerun()


def navigate(page):
    st.session_state["preview_page" if preview else "active_page"] = page
    st.session_state.active_editor = None


def create_card(card):
    # Save first so a failed write never destroys the recoverable draft.
    save_card(card)
    if draft_id := st.session_state.get("interview_draft_id"):
        delete_draft(draft_id)
    st.session_state.pop("interview_draft_id", None)
    st.session_state.interview_messages = []
    navigate("진료 카드")
    persist(card)


def sync_draft(widget_key, draft_key):
    st.session_state[draft_key] = st.session_state[widget_key]
    if draft_key in ("conversation", "new_card_title"):
        checkpoint_draft()


def render_document_questions(card, indexed_suggestions):
    st.caption("다음 진료에서 물어볼 질문")
    if not indexed_suggestions:
        st.write("이 내용에 대해 추가로 추천할 질문이 없습니다.")
    for index, suggestion in indexed_suggestions:
        st.write(suggestion["text"])
        st.caption(suggestion["reason"])
        added = any(q["text"] == suggestion["text"] for q in card["questions"])
        if st.button(
            "질문 목록에 추가됨" if added else "질문 목록에 추가",
            key=f"suggestion_{card['id']}_{index}",
            disabled=added,
        ):
            card["questions"].append({
                "id": str(uuid4()), "text": suggestion["text"],
                "evidence": None, "confirmed": False,
                "suggestion_source": suggestion["evidence"],
            })
            persist(card)


def render_document_guidance(card, guidance):
    st.subheader("문서 설명과 다음 진료 질문")
    pending = list(enumerate(guidance["suggestions"]))
    for index, finding in enumerate(guidance["findings"]):
        if index:
            st.divider()
        st.caption("원문")
        st.text(finding["evidence"])
        st.caption("쉬운 설명")
        st.write(finding["explanation"])
        related = [(i, s) for i, s in pending if s["evidence"] == finding["evidence"]]
        render_document_questions(card, related)
        linked = {i for i, _ in related}
        pending = [(i, s) for i, s in pending if i not in linked]
    # Earlier cards can contain recommendations that have no paired explanation.
    for index, suggestion in pending:
        st.divider()
        st.caption("원문")
        st.text(suggestion["evidence"])
        render_document_questions(card, [(index, suggestion)])
    if not guidance["findings"] and not pending:
        st.info("설명하거나 질문으로 만들 수 있는 내용을 찾지 못했습니다.")


def start_card(conversation=""):
    if st.session_state.get("new_card") or st.session_state.get("interview_messages"):
        checkpoint_draft()
    st.session_state.interview_draft_id = str(uuid4())
    for key in ("interview_text", "clear_interview_text", "pending_edit_interview"):
        st.session_state.pop(key, None)
    st.session_state.card_picker = None
    st.session_state.new_card = True
    st.session_state.conversation = conversation
    st.session_state.imported_share = False
    st.session_state.pop("conversation_input", None)
    st.session_state.pop("new_card_title_input", None)
    st.session_state.pop("new_card_title", None)
    st.session_state.pop("chat_error", None)
    st.session_state.interview_messages = []
    checkpoint_draft()
    navigate("상담")


def open_saved_conversation(card):
    start_card(card["conversation"])


def select_card():
    card_id = st.session_state.card_picker
    if card_id is None:
        return
    st.session_state.card = load_card(card_id)
    st.session_state.new_card = False
    st.session_state.pop("chat_error", None)
    navigate("진료 카드")


def open_editor(editor_id):
    st.session_state.active_editor = editor_id


def close_editor():
    st.session_state.active_editor = None


def editor_button(label, editor_id):
    st.button(label, key="open_" + editor_id, on_click=open_editor, args=(editor_id,))
    return st.session_state.get("active_editor") == editor_id


def render_question(card, question, *, completed_group=False):
    with st.container(border=True):
        st.markdown(
            f'<p class="question-text">{escape(question["text"])}</p>',
            unsafe_allow_html=True,
        )
        st.caption("확인 완료" if question.get("resolved") else "확인할 질문")
        if question["evidence"]:
            st.caption("문서 근거 확인 완료" if question["confirmed"] else "문서 근거 있음")
            with (st.container() if completed_group else st.expander("근거 원문 보기")):
                st.text(question["evidence"])
                if question.get("explanation"):
                    st.write(question["explanation"])
        if question.get("resolved"):
            if question.get("answer_note"):
                st.caption("진료 때 들은 답")
                st.text(question["answer_note"])
            if st.button("확인 완료 취소", key="reopen_" + question["id"]):
                question.update(resolved=False, confirmed=False)
                persist(card)
        elif editor_button("확인 완료로 표시", "complete_" + question["id"]):
            with st.form("answer_" + question["id"]):
                answer_note = st.text_area(
                    "진료 때 들은 답 메모 (선택)", key="answer_note_" + question["id"],
                    value=question.get("answer_note", ""),
                )
                if st.form_submit_button("확인 완료"):
                    question.update(
                        answer_note=answer_note.strip(), resolved=True,
                        confirmed=bool(question.get("evidence")),
                    )
                    persist(card)
            st.button("취소", key="cancel_complete_" + question["id"], on_click=close_editor)
        if editor_button("질문 수정", "question_" + question["id"]):
            with st.form("edit_" + question["id"]):
                edited = st.text_input("질문 수정", key="edit_text_" + question["id"], value=question["text"])
                if st.form_submit_button("질문 저장"):
                    if edited.strip():
                        if edited.strip() != question["text"]:
                            question.update(text=edited.strip(), evidence=None, confirmed=False, explanation=None, resolved=False)
                        persist(card)
                    st.error("질문을 입력해 주세요.")
            st.button("취소", key="cancel_" + question["id"], on_click=close_editor)



if preview:
    page = st.session_state.setdefault("preview_page", "상담")
    card = render_preview(page, navigate, render_document_guidance, persist)
else:
    if "pending_card_id" in st.session_state:
        st.session_state.card_picker = st.session_state.pop("pending_card_id")
    saved_cards = list_cards()
    if saved_cards:
        titles = {item["id"]: item.get("title") or "저장된 카드 " + item["id"][:8] for item in saved_cards}
        if "card_picker" not in st.session_state:
            st.session_state.card_picker = st.session_state.card["id"]
        st.selectbox(
            "보관한 카드", list(titles), index=None,
            placeholder="열 카드 선택", format_func=titles.__getitem__,
            key="card_picker", on_change=select_card,
        )
    st.button("+ 새 카드 만들기", on_click=start_card, type="primary")
    drafts = list_drafts()
    if drafts:
        with st.expander("작성 중인 상담 이어서 하기"):
            st.caption("이 앱의 저장 공간에 보관된 초안입니다.")
            for draft in drafts:
                label = draft["title"] or (draft["messages"][0]["content"][:30] if draft["messages"] else "작성 중인 상담")
                st.button(label + " · 이어서 작성", key="resume_" + draft["id"], on_click=resume_draft, args=(draft,))
    card = None if st.session_state.get("new_card") else deepcopy(st.session_state.card)
    page = st.session_state.active_page
if preview and page != "진료 카드":
    pass
elif page == "상담":
    if card is None:
        st.subheader("진료 준비 상담")
        st.session_state.setdefault("new_card_title_input", st.session_state.get("new_card_title", ""))
        title = st.text_input("카드 이름 (선택)", placeholder="예: 오른쪽 손목 진료", key="new_card_title_input",
                              on_change=sync_draft, args=("new_card_title_input", "new_card_title"))
        render_interview(title, create_card)
        imported = st.session_state.get("imported_share", False)
        with st.expander("가져온 대화 확인·수정" if imported else "상담 원문 직접 붙여넣기",
                         expanded=bool(st.session_state.get("conversation"))):
            if imported:
                st.caption("가져온 대화의 화자와 순서를 확인한 뒤 카드를 만들어 주세요.")
            st.session_state.setdefault("conversation_input", st.session_state.get("conversation", ""))
            conversation = st.text_area(
                "상담 기록", key="conversation_input", height=160,
                placeholder="환자: 지난주부터 손목이 아파요.",
                help="발화가 바뀔 때마다 새 줄에서 환자: 또는 AI:로 시작해 주세요.",
                on_change=sync_draft, args=("conversation_input", "conversation"),
            )
            if st.button("진료 준비 카드 만들기", type="primary", disabled=not conversation.strip()):
                try:
                    with st.spinner("상담을 정리하고 있습니다"):
                        memo, questions = analyze_conversation(conversation, live=True)
                except Exception as error:
                    st.error(str(error))
                else:
                    create_card({
                        "id": str(uuid4()), "title": title.strip() or "진료 준비 상담", "conversation": conversation,
                        "memo": memo, "document": None,
                        "questions": [
                            {"id": str(uuid4()), "text": question, "evidence": None, "confirmed": False}
                            for question in questions
                        ],
                    })
    else:
        st.caption("저장 문서로 질문 중" if card.get("document") else "진료 카드로 질문 중")
        st.subheader(card.get("title", "저장된 진료 카드"))
        if card.get("conversation"):
            with st.expander("진료 준비 상담 원문"):
                st.text(card["conversation"])
        render_followup(card, persist)
elif card is None:
    st.info("상담에서 진료 카드를 먼저 만들어 주세요.")
    st.button("상담으로 가기", on_click=navigate, args=("상담",))
elif page == "진료 카드":
    st.subheader(card.get("title", "저장된 진료 카드"))
    with st.container():
        st.markdown('<span class="title-edit-marker"></span>', unsafe_allow_html=True)
        if editor_button("카드 이름 수정", "title_" + card["id"]):
            with st.form("title_" + card["id"]):
                edited_title = st.text_input("카드 이름", value=card.get("title", "진료 카드"))
                if st.form_submit_button("이름 저장"):
                    if edited_title.strip():
                        card["title"] = edited_title.strip()
                        persist(card)
                    st.error("카드 이름을 입력해 주세요.")
            st.button("취소", key="cancel_title", on_click=close_editor)
        st.download_button("카드 내보내기 · 인쇄용 HTML", export_html(card), file_name="clinic-card-" + card["id"][:8] + ".html", mime="text/html")
        st.caption("다운로드한 파일을 브라우저에서 열면 인쇄하거나 PDF로 저장할 수 있습니다.")
        if has_memo_instruction_echo(card["memo"]):
            st.warning("저장된 메모에 증상 대신 분석 안내 문구가 들어 있습니다. 상담 원문을 다시 분석해 주세요.")
            st.button("저장된 상담으로 카드 다시 만들기", on_click=open_saved_conversation, args=(card,))
        with st.expander("가져온 상담 원문"):
            st.text(card["conversation"])
        st.subheader("진료실에서 말할 내용")
        lines = memo_lines(card["memo"])
        if lines:
            escaped = [re.sub(r"([\\`*_{}\[\]()<>#+.!|~&-])", r"\\\1", line) for line in lines]
            st.markdown("\n".join(f"- {line}" for line in escaped))
        if editor_button("메모 수정", "memo_" + card["id"]):
            with st.form("memo_" + card["id"]):
                memo = st.text_area("말하기 메모", value="\n".join(lines), help="한 줄에 한 항목씩 작성해 주세요.")
                if st.form_submit_button("메모 저장"):
                    edited = memo_lines(memo)
                    if edited:
                        card["memo"] = "\n".join(edited)
                        persist(card)
                    st.error("메모를 입력해 주세요.")
            st.button("취소", key="cancel_memo", on_click=close_editor)

        st.divider()
        st.subheader("의료진에게 물어볼 질문")
        if not card["questions"]:
            st.info("상담에서 환자가 직접 물어본 질문이 없습니다. 궁금한 점은 아래에서 추가할 수 있습니다.")
        pending = [question for question in card["questions"] if not question.get("resolved")]
        resolved = [question for question in card["questions"] if question.get("resolved")]
        for question in pending:
            render_question(card, question)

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

        if resolved:
            with st.expander(f"확인 완료 질문 ({len(resolved)})"):
                for question in resolved:
                    render_question(card, question, completed_group=True)
elif page == "문서":
    st.caption(card.get("title", "저장된 진료 카드"))
    if st.session_state.pop("document_saved", False):
        st.success("문서 원문을 저장했습니다.")
    with st.container():
        st.subheader("문서 올리기")
        upload_column, read_column = st.columns([3, 2])
        with upload_column:
            upload = st.file_uploader(
                "사진 올리기", type=["png", "jpg", "jpeg"], key="upload_" + card["id"]
            )
        draft_key = "document_draft_" + card["id"]
        widget_key = "document_input_" + card["id"]
        with read_column:
            read_clicked = st.button("글자 읽기", disabled=upload is None)
            if read_clicked and upload is not None:
                try:
                    with st.spinner("사진에서 글자를 읽고 있습니다"):
                        st.session_state[draft_key] = read_image(upload.getvalue(), cloud=session_db.get() is not None)
                        st.session_state[widget_key] = st.session_state[draft_key]
                except Exception as error:
                    st.error(f"OCR 처리 실패 · {error}")
        with st.expander("OCR 원문 확인·수정", expanded=read_clicked or not card.get("document")):
            if upload is not None:
                st.image(upload.getvalue(), caption="OCR 결과와 원본을 대조해 주세요.")
            st.session_state.setdefault(widget_key, st.session_state.get(draft_key, card.get("document") or ""))
            document = st.text_area(
                "문서 내용 확인 및 수정", key=widget_key, height=140,
                on_change=sync_draft, args=(widget_key, draft_key),
            )
            if st.button("원문 저장", type="primary"):
                try:
                    store_document(card, document)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.session_state.document_saved = True
                    persist(card)
            st.caption("원문 저장은 AI 연결 없이 가능합니다. 저장한 원문으로 질문 근거를 분석할 수 있습니다.")
            unsaved = document != (card.get("document") or "")
            if unsaved:
                st.caption("수정한 내용을 분석하려면 먼저 원문을 저장해 주세요.")
            if st.button("저장된 문서로 질문 분석", disabled=not card.get("document") or unsaved):
                try:
                    with st.spinner("질문의 근거를 확인하고 있습니다"):
                        answers = match_document(card["document"], card["questions"])
                except Exception as error:
                    st.error(f"문서 분석 실패 · {error}")
                else:
                    for question in card["questions"]:
                        answer = answers.get(question["id"])
                        question.update(
                            evidence=answer.evidence if answer else None,
                            explanation=answer.explanation if answer else None,
                            confirmed=False,
                        )
                    persist(card)
        if card["document"]:
            st.button("이 문서로 질문하기", type="primary", on_click=navigate, args=("상담",))
            with st.expander("저장된 문서 원문"):
                st.text(card["document"])
            if st.button("쉬운 설명과 다음 진료 질문 만들기"):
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
                render_document_guidance(card, guidance)

with st.container():
    st.markdown('<span class="bottom-nav-marker"></span>', unsafe_allow_html=True)
    pages = ("상담", "진료 카드", "문서")
    for name, column in zip(pages, st.columns(len(pages))):
        with column:
            st.button(name, key="nav_" + name, use_container_width=True, on_click=navigate, args=(name,),
                      type="primary" if name == page else "secondary")

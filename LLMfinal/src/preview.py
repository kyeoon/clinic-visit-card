"""Offline walkthrough with session-only edits and no inference."""
from copy import deepcopy
import json
import os
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4

import streamlit as st


def check_model():
    model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    try:
        with urlopen(base + "/api/tags", timeout=5) as response:
            names = {item["name"] for item in json.load(response)["models"]}
    except (OSError, ValueError, KeyError, TypeError):
        return False, "Ollama에 연결할 수 없습니다. 서버 주소와 실행 상태를 확인해 주세요."
    if model not in names and model + ":latest" not in names:
        return False, f"서버에 {model} 모델이 없습니다. ollama pull {model} 명령으로 준비해 주세요."
    return True, f"{model} 설치 확인 · 실제 응답은 상담을 보내 확인해 주세요."


def render_preview(page, navigate, render_guidance, persist):
    st.info("손목 통증 사례를 재구성한 예시입니다. AI 호출 없이 진행하며 수정 내용은 이 세션에만 남습니다.")
    fixture = Path(__file__).resolve().parents[1] / "samples" / "wrist_preview.json"
    sample = json.loads(fixture.read_text(encoding="utf-8-sig"))
    if st.button("체험 초기화"):
        st.session_state.pop("preview_card", None)
        navigate("상담")
        st.rerun()
    if "preview_card" not in st.session_state:
        card = sample["card"]
        card["id"] = str(uuid4())
        for question in card["questions"]:
            question["id"] = str(uuid4())
        st.session_state.preview_card = card
    card = deepcopy(st.session_state.preview_card)
    if page == "상담":
        if card["document"]:
            st.subheader("진료 후 궁금한 점")
            with st.expander("진료 전 상담 다시 보기"):
                st.text(card["conversation"])
            options = {item["question"]: item for item in sample["followup"]}
            selected = st.radio("안내문을 보고 궁금한 질문을 선택해 보세요.", list(options),
                                key="preview_question_" + card["id"])
            item = options[selected]
            with st.chat_message("assistant"):
                if item.get("evidence"):
                    st.success("답변 가능 · 안내문에서 확인했어요")
                    st.write(item["answer"])
                    st.caption("근거 원문")
                    st.text(item["evidence"])
                else:
                    st.info("답변 보류 · 의료진에게 확인해 주세요")
                    st.write(item["answer"])
                    added = any(q["text"] == selected for q in card["questions"])
                    if st.button("질문 목록에 추가됨" if added else "의료진에게 물어볼 질문에 추가",
                                 key="preview_add_" + selected, disabled=added):
                        card["questions"].append(dict(id=str(uuid4()), text=selected, evidence=None, confirmed=False))
                        persist(card)
        else:
            st.subheader("과제 마감 전, 오른쪽 손목이 아파요")
            for line in card["conversation"].splitlines():
                speaker, message = line.split(": ", 1)
                with st.chat_message("user" if speaker == "환자" else "assistant"):
                    st.write(message)
        st.button("진료 카드 열기", on_click=navigate, args=("진료 카드",))
    elif page == "문서":
        st.subheader("손목 진료 안내문 예시")
        if not card["document"] and st.button("예시 문서 불러오기"):
            card["document"] = sample["document"]
            card["guidance"] = sample["guidance"]
            for question in card["questions"]:
                index = sample["links"].get(question["text"])
                if index is not None:
                    finding = card["guidance"]["findings"][index]
                    question.update(evidence=finding["evidence"], explanation=finding["explanation"])
            persist(card)
        if card["document"]:
            st.text(card["document"])
            render_guidance(card, card["guidance"])
            st.button("후속 질문과 근거 보기", on_click=navigate, args=("상담",))
    else:
        st.button("예시 문서로 이동", on_click=navigate, args=("문서",))
    return card

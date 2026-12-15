"""LLM turn interpretation + deterministic, auditable interview control.

Only patient evidence can update facts. The model never chooses a question,
counts turns, or writes the final question. Memory is scoped to this transcript.
"""
from copy import deepcopy
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict
from src.analysis_backend import infer, resolve_ocr_quote

TOPICS = ("시작 시점", "부위", "양상", "강도", "악화·완화 요인", "동반 증상", "일상 영향")
Topic = Literal["시작 시점", "부위", "양상", "강도", "악화·완화 요인", "동반 증상", "일상 영향"]


class Update(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: Topic
    status: Literal["확인됨", "불명확", "모름"]
    quote: str
    correction: bool


class TurnInterpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    updates: list[Update]
    urgent: bool
    urgent_quote: str


class SemanticReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved_topics: list[Topic]


QUESTIONS = {
    "부위": ("가장 불편한 곳이 어디인가요? 전체적으로 아픈지, 특히 아픈 곳이 있는지 말씀해 주세요.",
             "위치를 구분하기 어렵다면 괜찮아요. 전체적으로 아픈지, 한쪽이 특히 아픈지만 알려주시겠어요?"),
    "양상": ("어떤 느낌으로 아픈가요? 예를 들어 찌르거나 쑤시는 느낌처럼 편하게 표현해 주세요.",
             "느낌을 표현하기 어렵다면 넘어가도 괜찮아요. 찌르는 느낌이나 묵직한 느낌 중 가까운 것이 있나요?"),
    "강도": ("얼마나 아픈가요? 0은 전혀 아프지 않음, 10은 견디기 힘든 아픔이라고 할 때 어느 정도인가요?",
             "숫자로 표현하기 어렵다면, 약한 편인지 심한 편인지 말씀해 주시겠어요?"),
    "악화·완화 요인": ("언제 더 아프거나 덜 아픈가요? 시간이나 움직임에 따라 달라지는 게 없다면 없다고 해주세요.",
                        "더 아프거나 덜 아픈 상황이 떠오르나요? 모르겠다면 넘어가도 괜찮아요."),
    "동반 증상": ("아픈 것 말고 함께 느껴지는 다른 불편함도 있나요? 없다면 없다고 해주세요.",
                   "함께 느껴지는 다른 불편함이 있는지 모르겠다면 넘어가도 괜찮아요. 떠오르는 것이 있나요?"),
    "시작 시점": ("언제부터 아프기 시작했나요? 정확한 시간이 아니어도 괜찮아요.",
                   "오늘 시작됐는지, 며칠 전부터였는지 기억나시나요? 모르겠다면 넘어가도 괜찮아요."),
    "일상 영향": ("아파서 잠을 자거나 평소 하던 일을 하는 데 어려움이 있나요?",
                   "평소보다 하기 어려워진 일이 있나요? 떠오르지 않으면 넘어가도 괜찮아요."),
}
UNKNOWN = {"모르겠어", "모르겠어요", "몰라", "몰라요", "잘모르겠어", "잘모르겠어요",
           "기억안나", "기억안나요", "넘어가자", "넘어가주세요", "말하기싫어", "말하기싫어요"}
NEGATIVE = {"없어", "없어요", "없습니다", "아니", "아니요", "아뇨"}
URGENT_MESSAGE = "지금 말씀하신 상태는 채팅만으로 확인하기 어렵습니다. 상담을 이어가기보다 바로 의료진의 도움을 받아 주세요. 입력한 내용은 진료 카드로 정리할 수 있습니다."


def empty_memory():
    return {"version": 2, "slots": {t: {"status": "미확인", "quote": ""} for t in TOPICS},
            "asked": {t: 0 for t in TOPICS}, "pending_topic": ""}


def short_answer(text):
    return re.sub(r"[\s.!?。！？]", "", text)


def load_memory(messages):
    for message in reversed(messages[:-1]):
        saved = message.get("interview_flow", {})
        if saved.get("version") == 2:
            return deepcopy(saved)
    # Do not trust model-counted legacy memory. Existing text is reinterpreted once.
    return empty_memory()


def interpret(messages, memory):
    latest = messages[-1]["content"]
    pending = memory["pending_topic"]
    compact = short_answer(latest)
    if pending and compact in UNKNOWN | NEGATIVE:
        status = "모름" if compact in UNKNOWN or pending not in ("동반 증상", "악화·완화 요인", "일상 영향") else "확인됨"
        return TurnInterpretation(updates=[Update(topic=pending, status=status, quote=latest,
                                                correction=False)], urgent=False, urgent_quote=""), True
    clean = [{"role": m["role"], "content": m["content"]} for m in messages]
    result = infer(
        "환자 답변에서 항목별 정보를 추출하세요. 질문을 생성하지 마세요. "
        "최신 환자 발화에서 새로 알게 된 정보만 updates에 넣고, 없는 항목은 넣지 마세요. "
        "bootstrap=true일 때만 이전 환자 발화도 정리하세요. AI 발화는 사실 근거가 아닙니다. "
        "quote는 환자의 연속 원문 그대로 복사하세요. 각 topic은 최대 한 번만 넣으세요. "
        "시작 시점=언제 시작했는지, 양상=찌름/쑤심 등 느낌, 강도=얼마나 심한지, "
        "악화·완화 요인=시간/행동에 따른 심해짐·덜해짐. '어젯밤부터'는 시작 시점이지 악화 요인이 아닙니다. "
        "'밤에는 심하고 낮에는 괜찮아'는 악화·완화 요인입니다. '잠을 못자'는 일상 영향입니다. "
        "'배'처럼 넓은 부위만 말하면 부위는 불명확으로 기록하세요. "
        "pending_topic과 다른 내용을 답해도 실제 답한 항목에 넣으세요. "
        "모름/답변 거절은 pending_topic의 모름 상태입니다. 다른 증상 질문에 '없어'는 확인된 부정입니다. "
        "이전 답을 명시적으로 고친 경우만 correction=true입니다. "
        "즉각적인 의료진 도움이 필요하다고 판단되는 호소는 urgent=true와 정확한 urgent_quote로 표시하세요. "
        "진단이나 처방을 만들지 마세요.",
        {"messages": clean, "memory": memory, "bootstrap": not any("interview_flow" in m for m in messages[:-1])},
        TurnInterpretation, max_input_chars=22000,
    )
    return result, False


def apply_updates(memory, result, sources, approved):
    changed, rejected = [], []
    counts = {t: sum(u.topic == t for u in result.updates) for t in TOPICS}
    for update in result.updates:
        quote = next((q for text in sources if (q := resolve_ocr_quote(text, update.quote)) is not None), None) if update.quote else None
        if counts[update.topic] != 1 or quote is None or update.topic not in approved:
            rejected.append(update.topic)
            continue
        old = memory["slots"][update.topic]
        if old["status"] in ("확인됨", "모름") and not update.correction:
            continue
        memory["slots"][update.topic] = {"status": update.status, "quote": quote}
        changed.append(update.topic)
    return changed, rejected


def select_question(memory):
    candidates = [t for t in QUESTIONS if memory["slots"][t]["status"] in ("미확인", "불명확")
                  and memory["asked"][t] < 2]
    # Ask fresh topics first; at most one clarification, counted only when displayed.
    return next((t for t in candidates if memory["asked"][t] == 0), candidates[0] if candidates else "")


def acknowledgement(memory, changed):
    if any(memory["slots"][t]["status"] == "모름" for t in changed):
        return "괜찮아요. 그 부분은 넘어갈게요. "
    if "양상" in changed:
        return "어떤 느낌인지 말씀해 주셨네요. "
    if "악화·완화 요인" in changed:
        return "언제 더 아프거나 덜한지 기록했어요. "
    if "동반 증상" in changed:
        return "함께 느끼는 불편함에 대한 답도 기록했어요. "
    return "말씀하신 내용은 기록했어요. " if changed else ""


def interview(messages):
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("상담할 환자 발화가 필요합니다.")
    # Retrying a successful turn must not consume another question or model call.
    if "interview_reply" in messages[-1] and "interview_flow" in messages[-1]:
        return messages[-1]["interview_reply"]
    memory = load_memory(messages)
    result, direct = interpret(messages, memory)
    bootstrap = not any("interview_flow" in m for m in messages[:-1])
    sources = [m["content"] for m in messages if m["role"] == "user"] if bootstrap else [messages[-1]["content"]]
    candidates = [u for u in result.updates if u.quote and any(resolve_ocr_quote(s, u.quote) is not None for s in sources)]
    if direct:
        approved = [u.topic for u in candidates]
    elif candidates:
        review = infer(
            "각 update의 원문이 지정 항목을 실제로 설명하는지 검토하고 맞는 topic만 approved_topics에 반환하세요. "
            "문자열이 같아도 의미가 틀리면 거절하세요. 시작 시점(언제부터)과 심해지는 조건(언제 더)을 구분하세요. "
            "'어젯밤부터'를 악화·완화 요인으로 승인하지 마세요. '찌르는 느낌'은 양상이지 강도가 아닙니다. "
            "없는 증상·숫자·진단은 승인하지 마세요. 모름/부정의 대상은 직전 실제 질문입니다. "
            "correction=true는 기존 내용을 명시적으로 정정할 때만 승인하세요. "
            "미확인 정보는 미확인으로 남겨도 됩니다.",
            {"patient_sources": sources, "previous_question_topic": memory["pending_topic"],
             "previous_slots": memory["slots"], "updates": [u.model_dump() for u in candidates]},
            SemanticReview, max_input_chars=22000,
        )
        approved = review.approved_topics
    else:
        approved = []
    changed, rejected = apply_updates(memory, result, sources, approved)
    urgent = bool(result.urgent and result.urgent_quote and any(
        resolve_ocr_quote(text, result.urgent_quote) is not None for text in sources))
    topic = "" if urgent else select_question(memory)
    if urgent:
        reply = URGENT_MESSAGE
    elif topic:
        reply = acknowledgement(memory, changed) + QUESTIONS[topic][memory["asked"][topic]]
        memory["asked"][topic] += 1
    else:
        reply = ("말씀하신 내용으로 진료 카드를 만들 수 있어요. 아래 ‘이 상담으로 진료 카드 만들기’를 눌러 확인해 주세요. "
                 "추가하거나 정정할 내용이 있으면 계속 말씀해 주세요.")
    memory["pending_topic"] = topic
    messages[-1]["interview_flow"] = memory
    messages[-1]["interview_reply"] = reply
    messages[-1]["interview_trace"] = {"changed": changed, "rejected": rejected, "selected_topic": topic, "urgent": urgent}
    return reply

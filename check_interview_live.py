"""Replay the supplied synthetic interview with the configured live model.

Replies and state are printed for human assessment, not scored as clinical accuracy.
"""
from chat_backend import interview


def run():
    messages = []
    for text in ["어젯밤부터 배가 아파서 잠을 못자", "누가 막 배를 찌르는 것 같아",
                 "밤에는 많이 아프고 낮에는 좀 괜찮아", "모르겠어", "없어"]:
        messages.append({"role": "user", "content": text})
        print("\n환자:", text, flush=True)
        reply = interview(messages)
        print("상담:", reply, flush=True)
        memory = messages[-1].get("interview_memory", {})
        print("유지된 정보:", {k: v["patient_quote"] for k, v in memory.items()
                              if v["status"] in ("확인됨", "모름")}, flush=True)
        messages.append({"role": "assistant", "content": reply})
    print("\n확인: 시작 시점 재질문, 전문 항목명, 답변 무시 여부를 살펴보세요.")
    print("고정 발화를 재생하므로 '모르겠어/없어'는 직전 실제 질문에 따라 다른 항목의 답이 됩니다.")


if __name__ == "__main__":
    run()

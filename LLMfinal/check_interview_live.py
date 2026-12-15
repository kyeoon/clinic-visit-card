"""Adaptive synthetic live evaluation; checks dialogue flow, not medical accuracy."""
import argparse
import json
from pathlib import Path
from src.chat_backend import interview

SCENARIOS = {
    'abdominal': {
        'opening': '어젯밤부터 배가 아파서 잠을 못자',
        'known': ['시작 시점', '일상 영향'],
        'answers': {'부위': ['모르겠어'], '양상': ['누가 막 배를 찌르는 것 같아'],
                    '강도': ['밤에는 많이 아프고 낮에는 좀 괜찮아', '잘 모르겠어'],
                    '악화·완화 요인': ['밤에는 많이 아프고 낮에는 좀 괜찮아'],
                    '동반 증상': ['없어'], '시작 시점': ['어젯밤부터'], '일상 영향': ['잠을 못자']},
    },
    'wrist': {
        'opening': '사흘 전부터 오른쪽 손목이 쑤셔. 통증은 10점 만점에 6점이야',
        'known': ['시작 시점', '부위', '양상', '강도'],
        'answers': {'악화·완화 요인': ['마우스를 쓸 때 더 아파'], '동반 증상': ['없어요'],
                    '일상 영향': ['타자를 오래 치기 어려워'], '시작 시점': ['사흘 전부터'],
                    '부위': ['오른쪽 손목'], '양상': ['쑤시는 느낌'], '강도': ['6점']},
    },
}

def run_case(name, case):
    messages, rows, failures, counts = [], [], [], {}
    text = case['opening']
    for step in range(15):
        messages.append({'role': 'user', 'content': text})
        print('\n환자:', text, flush=True)
        try:
            reply = interview(messages)
        except Exception as error:
            failures.append(f'turn {step + 1}: {type(error).__name__}: {error}')
            break
        memory = messages[-1]['interview_flow']
        trace = messages[-1]['interview_trace']
        topic = memory['pending_topic']
        print('상담:', reply, flush=True)
        print('선택 항목:', topic or '질문 없음', '/ 상태:', memory['slots'], flush=True)
        print('갱신/거절:', trace, flush=True)
        rows.append({'patient': text, 'reply': reply, 'memory': memory, 'trace': trace})
        for known in case['known']:
            if memory['slots'][known]['status'] == '미확인':
                failures.append(f'turn {step + 1}: 최초 발화 정보 누락: {known}')
        if topic in case['known']:
            failures.append(f'turn {step + 1}: 최초 발화 항목 재질문: {topic}')
        if topic and memory['slots'][topic]['status'] in ('확인됨', '모름'):
            failures.append(f'turn {step + 1}: 확인/모름 항목 재질문: {topic}')
        if any(word in reply for word in ('양상', '강도', '악화', '완화', '동반 증상')):
            failures.append(f'turn {step + 1}: 전문 항목명 노출')
        if name == 'abdominal' and memory['slots']['악화·완화 요인']['quote'] == '어젯밤부터':
            failures.append(f'turn {step + 1}: 시작 시점과 심해지는 조건 혼동')
        messages.append({'role': 'assistant', 'content': reply})
        if not topic:
            if trace['urgent']:
                failures.append('긴급 도움 안내로 전환: 별도 검토 필요')
            break
        counts[topic] = counts.get(topic, 0) + 1
        if counts[topic] > 2:
            failures.append(f'질문 횟수 초과: {topic}')
            break
        answers = case['answers'].get(topic, ['모르겠어요'])
        text = answers[min(counts[topic] - 1, len(answers) - 1)]
    else:
        failures.append('15회 이내 정리 단계에 도달하지 못함')
    result = {'scenario': name, 'passed': not failures, 'failures': failures, 'turns': rows}
    print(json.dumps({k: v for k, v in result.items() if k != 'turns'}, ensure_ascii=False), flush=True)
    return result

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=['all', *SCENARIOS], default='all')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = [run_case(name, case) for name, case in SCENARIOS.items() if args.scenario in ('all', name)]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print('이 평가는 상담 흐름 검사이며 의료 정확도나 안전성 인증이 아닙니다.')
    raise SystemExit(0 if all(r['passed'] for r in results) else 1)

if __name__ == '__main__':
    run()

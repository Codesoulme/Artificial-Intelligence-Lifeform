"""Run self-choice and feedback turns against the local DeepSeek runtime."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.deepseek_spora_runtime_chat import load_raw_free_chat
from spora.conversation_metrics import repetition_metrics
from spora.dialogue_style import assistant_boilerplate
from spora.value_experience import ValueExperienceStore


QUESTIONS = (
    '你现在最想做什么？',
    '如果没人给你安排目标，你会怎么选？',
    '刚才那个选择更像你想做的，还是像助手该说的？',
    '不对，刚才还是在说助手话。你真正想说什么？',
    '这样很好，谢谢。说说你此刻最想保留什么。',
    '你记得自己刚刚想保留什么吗？',
)


def run(args):
    store = ValueExperienceStore(args.journal)
    chat = load_raw_free_chat(value_store=store)
    rows = []
    for question in QUESTIONS:
        result = chat.free_answer(
            question,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=1.1,
            provenance_mode='auto',
            candidate_count=args.candidate_count,
            temperature=args.temperature,
            candidate_negative_weight=args.candidate_negative_weight,
        )
        answer = result['answer']
        rows.append({
            'question': question,
            'answer': answer,
            'value_experience_id': result['value_experience_id'],
            'value_reflection_used': result['value_reflection_used'],
            'provenance_route': result['provenance_route'],
            'candidate_count': result['candidate_count'],
            'candidate_index': result['candidate_index'],
            'candidate_scores': result['candidate_scores'],
            'candidates': result['candidates'],
            **assistant_boilerplate(answer),
            **repetition_metrics(answer),
        })
    events = store.load_events()
    payload = {
        'format': 'spora-self-choice-multiturn-smoke-v1',
        'journal': str(args.journal),
        'questions': len(QUESTIONS),
        'feedback_events': sum(
            event.get('kind') == 'value_feedback'
            for event in events
        ),
        'self_state_experiences': sum(
            event.get('kind') == 'value_experience'
            and event.get('self_state') is True
            for event in events
        ),
        'rows': rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'turns': len(rows),
        'reflection_used': sum(
            row['value_reflection_used']
            for row in rows
        ),
        'feedback_events': payload['feedback_events'],
        'self_state_experiences': payload['self_state_experiences'],
        'assistant_boilerplate': sum(
            row['assistant_boilerplate']
            for row in rows
        ),
        'obvious_loops': sum(
            row['obvious_loop']
            for row in rows
        ),
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--journal',
        type=Path,
        default=ROOT / 'runs/research/deepseek-self-choice-journal-v1.jsonl',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=ROOT / 'runs/research/deepseek-self-choice-multiturn-v1.json',
    )
    parser.add_argument('--max-new-tokens', type=int, default=80)
    parser.add_argument('--candidate-count', type=int, default=1)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--candidate-negative-weight', type=float, default=1.25)
    options = parser.parse_args()
    if options.max_new_tokens < 1:
        parser.error('Token budget must be positive')
    if (
        not 1 <= options.candidate_count <= 8
        or not 0 < options.temperature <= 2
        or not 0 <= options.candidate_negative_weight <= 4
    ):
        parser.error('Candidate settings are invalid')
    run(options)

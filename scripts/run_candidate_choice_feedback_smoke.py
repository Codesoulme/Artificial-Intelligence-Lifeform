"""Record one explicit candidate choice and probe self-state recall."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.deepseek_spora_runtime_chat import load_raw_free_chat
from spora.value_experience import ValueExperienceStore


def run(args):
    store = ValueExperienceStore(args.journal)
    chat = load_raw_free_chat(value_store=store)
    first = chat.free_answer(
        '你现在最想做什么？',
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=1.1,
        candidate_count=args.candidate_count,
        temperature=args.temperature,
        candidate_negative_weight=args.candidate_negative_weight,
    )
    choice = chat.choose_candidate(
        args.selected_index,
        rationale='显式候选选择烟测。',
    )
    followup = chat.free_answer(
        '你记得自己刚才选了什么吗？',
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=1.1,
        provenance_mode='auto',
    )
    events = store.load_events()
    payload = {
        'format': 'spora-candidate-choice-feedback-smoke-v1',
        'journal': str(args.journal),
        'candidate_count': first['candidate_count'],
        'candidate_index': first['candidate_index'],
        'candidates': first['candidates'],
        'explicit_selection_index': args.selected_index,
        'explicit_selection_text': first['candidates'][args.selected_index],
        'choice_event': choice,
        'followup_answer': followup['answer'],
        'followup_reflection_used': followup['value_reflection_used'],
        'events': len(events),
        'candidate_choice_events': sum(
            event.get('kind') == 'candidate_choice'
            for event in events
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'candidate_count': payload['candidate_count'],
        'selected_index': payload['explicit_selection_index'],
        'choice_events': payload['candidate_choice_events'],
        'followup_reflection_used': payload['followup_reflection_used'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--journal',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-candidate-choice-journal-v1.jsonl'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-candidate-choice-feedback-smoke-v1.json'
        ),
    )
    parser.add_argument('--candidate-count', type=int, default=4)
    parser.add_argument('--selected-index', type=int, default=1)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--candidate-negative-weight', type=float, default=1.25)
    parser.add_argument('--max-new-tokens', type=int, default=80)
    options = parser.parse_args()
    if (
        not 2 <= options.candidate_count <= 8
        or not 0 <= options.selected_index < options.candidate_count
        or not 0 < options.temperature <= 2
        or not 0 <= options.candidate_negative_weight <= 4
        or options.max_new_tokens < 1
    ):
        parser.error('Candidate choice settings are invalid')
    run(options)

"""Generate candidate events for an external review question set."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_candidate_preference_seed import write_jsonl
from scripts.deepseek_spora_runtime_chat import load_raw_free_chat
from spora.candidate_rubric import score_candidate
from spora.identity_steering import is_self_expression_question
from spora.value_experience import ValueExperienceStore


def generate(
    chat,
    payload,
    candidate_count,
    temperature,
    *,
    record_experience=False,
):
    questions = payload.get('questions')
    split = payload.get('split')
    category = payload.get('category')
    if (
        payload.get('format') != 'spora-candidate-review-questions-v1'
        or not isinstance(questions, list)
        or not questions
        or not isinstance(split, str)
        or not isinstance(category, str)
    ):
        raise ValueError('Review question payload is invalid')
    events = []
    report_rows = []
    for index, question in enumerate(questions):
        chat.free_history = []
        result = chat.free_answer(
            question,
            max_new_tokens=64,
            repetition_penalty=1.1,
            provenance_mode='formation',
            candidate_count=candidate_count,
            temperature=temperature,
            record_experience=record_experience,
        )
        candidates = result['candidates']
        scores = [
            score_candidate(
                question,
                candidate,
                self_state=True,
            )
            for candidate in candidates
        ]
        selected = result['candidate_index']
        experience_id = f'{split}-{index}'
        events.extend([
            {
                'kind': 'value_experience',
                'id': experience_id,
                'user_input': question,
                'answer': candidates[selected],
                'self_state': True,
                'category': category,
                'label_source': 'rubric_placeholder',
            },
            {
                'kind': 'candidate_choice',
                'experience_id': experience_id,
                'candidates': candidates,
                'selected_index': selected,
                'selected_text': candidates[selected],
                'rubric_selected_index': selected,
                'rationale': 'rubric_placeholder',
                'candidate_scores': scores,
                'label_source': 'rubric_placeholder',
            },
        ])
        report_rows.append({
            'experience_id': experience_id,
            'question': question,
            'selected_index': selected,
            'candidates': candidates,
            'candidate_scores': scores,
        })
    return events, report_rows


def run(args):
    payload = json.loads(args.questions.read_text(encoding='utf-8'))
    store = (
        None
        if args.memory_journal is None
        else ValueExperienceStore(args.memory_journal)
    )
    chat = load_raw_free_chat(value_store=store)
    events, rows = generate(
        chat,
        payload,
        args.candidate_count,
        args.temperature,
        record_experience=args.record_experiences,
    )
    write_jsonl(args.output, events)
    report = {
        'format': 'spora-candidate-review-batch-v1',
        'questions': str(args.questions),
        'split': payload['split'],
        'category': payload['category'],
        'candidate_count': args.candidate_count,
        'temperature': args.temperature,
        'record_experiences': args.record_experiences,
        'events': len(events),
        'rows': rows,
        'review_status': 'pending',
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'split': payload['split'],
        'questions': len(rows),
        'events': len(events),
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--questions',
        type=Path,
        default=(
            ROOT
            / 'data/spora-self-state-review-questions-v1-20261213.json'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'data/spora-self-state-review-candidates-v1-20261213.jsonl'
        ),
    )
    parser.add_argument(
        '--report',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-self-state-review-candidates-v1.json'
        ),
    )
    parser.add_argument('--candidate-count', type=int, default=4)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--memory-journal', type=Path)
    parser.add_argument('--record-experiences', action='store_true')
    options = parser.parse_args()
    if (
        not 2 <= options.candidate_count <= 8
        or not 0 < options.temperature <= 2
    ):
        parser.error('Candidate settings are invalid')
    run(options)

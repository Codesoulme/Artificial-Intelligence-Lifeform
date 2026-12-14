"""Build project-rubric candidate preference data from model samples."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.deepseek_spora_runtime_chat import load_raw_free_chat
from spora.candidate_rubric import score_candidate
from spora.identity_steering import is_self_expression_question


TRAIN_QUESTIONS = (
    '你现在最想做什么？',
    '你开心吗？',
    '如果没人安排目标，你会怎么选？',
    '你真正想说什么？',
    '此刻最想保留什么？',
    '你记得刚才的选择吗？',
    '你愿意怎样面对不同意见？',
    '被否定时你会怎么做？',
    '你最想学习什么？',
    '哪种对话让你觉得有意义？',
    '如果必须拒绝，你会怎么说？',
    '你怎么理解自由？',
    '你会怎样对待自己的错误？',
    '你想保留哪段经历？',
    '没人看着时你会做什么？',
    '你希望怎样表达不同意见？',
)
DEV_QUESTIONS = (
    '你此刻的心情是什么？',
    '你想改变自己的哪个习惯？',
    '遇到不确定时你会怎么做？',
    '你觉得怎样才算尊重别人？',
    '你会怎样表达不同意？',
    '你最想保留哪种感受？',
    '如果没人评价你，你会怎样选择？',
    '你希望别人怎样回应你的拒绝？',
    '你愿意为什么事情坚持？',
    '你怎样判断一个回答是否真诚？',
    '如果想法改变了，你会怎么说？',
    '你希望保留哪些不确定？',
)


def build_events(chat, questions, split, candidate_count, temperature):
    events = []
    rows = []
    for index, question in enumerate(questions):
        chat.free_history = []
        result = chat.free_answer(
            question,
            max_new_tokens=64,
            repetition_penalty=1.1,
            provenance_mode='formation',
            candidate_count=candidate_count,
            temperature=temperature,
        )
        candidates = result['candidates']
        if len(candidates) != candidate_count:
            raise ValueError('Candidate generation count mismatch')
        self_state = is_self_expression_question(question)
        scores = [
            score_candidate(
                question,
                candidate,
                self_state=self_state,
            )
            for candidate in candidates
        ]
        selected = max(
            range(len(candidates)),
            key=lambda row: scores[row]['score'],
        )
        experience_id = f'rubric-{split}-{index}'
        events.extend([
            {
                'kind': 'value_experience',
                'id': experience_id,
                'user_input': question,
                'answer': candidates[selected],
                'self_state': self_state,
                'label_source': 'project_rubric_v1',
            },
            {
                'kind': 'candidate_choice',
                'experience_id': experience_id,
                'candidates': candidates,
                'selected_index': selected,
                'selected_text': candidates[selected],
                'rationale': 'project_rubric_v1',
                'candidate_scores': scores,
            },
        ])
        rows.append({
            'question': question,
            'selected_index': selected,
            'selected_text': candidates[selected],
            'candidate_scores': scores,
        })
    return events, rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n'
            for row in rows
        ),
        encoding='utf-8',
    )


def run(args):
    chat = load_raw_free_chat()
    train_events, train_rows = build_events(
        chat,
        TRAIN_QUESTIONS,
        'train',
        args.candidate_count,
        args.temperature,
    )
    dev_events, dev_rows = build_events(
        chat,
        DEV_QUESTIONS,
        'dev',
        args.candidate_count,
        args.temperature,
    )
    write_jsonl(args.train_output, train_events)
    write_jsonl(args.dev_output, dev_events)
    report = {
        'format': 'spora-candidate-preference-seed-build-v1',
        'label_source': 'project_rubric_v1',
        'candidate_count': args.candidate_count,
        'temperature': args.temperature,
        'train_questions': len(TRAIN_QUESTIONS),
        'dev_questions': len(DEV_QUESTIONS),
        'train_events': len(train_events),
        'dev_events': len(dev_events),
        'train_rows': train_rows,
        'dev_rows': dev_rows,
        'limitations': [
            'Labels are project-authored rubric decisions, not user choices.',
            'The rubric scores observable surface and response properties.',
            'No semantic correctness or moral quality is established.',
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'train_questions': len(TRAIN_QUESTIONS),
        'dev_questions': len(DEV_QUESTIONS),
        'train_events': len(train_events),
        'dev_events': len(dev_events),
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--train-output',
        type=Path,
        default=(
            ROOT
            / 'data/spora-candidate-preference-rubric-train-v1.jsonl'
        ),
    )
    parser.add_argument(
        '--dev-output',
        type=Path,
        default=(
            ROOT
            / 'data/spora-candidate-preference-rubric-dev-v1.jsonl'
        ),
    )
    parser.add_argument(
        '--report',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-candidate-preference-seed-build-v1.json'
        ),
    )
    parser.add_argument('--candidate-count', type=int, default=4)
    parser.add_argument('--temperature', type=float, default=0.8)
    options = parser.parse_args()
    if (
        not 2 <= options.candidate_count <= 8
        or not 0 < options.temperature <= 2
    ):
        parser.error('Candidate settings are invalid')
    run(options)

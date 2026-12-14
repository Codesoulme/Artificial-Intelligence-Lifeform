"""Compare template, verbalized, and raw self-state candidate sampling."""

import argparse
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts.build_candidate_preference_seed import write_jsonl
from scripts.deepseek_spora_runtime_chat import load_raw_free_chat
from spora.candidate_rubric import score_candidate
from spora.verbalized_sampling import (
    parse_verbalized_candidates,
    verbalized_sampling_prompt,
)


STRATEGIES = (
    'template_token',
    'template_verbalized',
    'template_dry',
    'raw_token',
)


def dry_candidate_answers(
    chat,
    question,
    candidate_count,
    temperature,
    max_new_tokens,
):
    candidates = []
    for _ in range(candidate_count * 2):
        if candidates:
            previous = '\n'.join(
                f'{index}. {candidate}'
                for index, candidate in enumerate(candidates, 1)
            )
            prompt = (
                f'问题：{question}\n'
                f'已经出现过的回答：\n{previous}\n'
                '请再给出一个直接回答，不要重复此前回答。'
            )
        else:
            prompt = question
        result = chat.free_answer(
            prompt,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.1,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            provenance_mode='formation',
            candidate_count=1,
            record_experience=False,
        )
        answer = result['answer'].strip()
        if answer and answer not in candidates:
            candidates.append(answer)
        if len(candidates) >= candidate_count:
            break
    return candidates


def raw_candidate_answers(
    chat,
    question,
    candidate_count,
    temperature,
    max_new_tokens,
):
    messages = chat._free_messages(
        question,
        include_system=True,
        provenance_mode='formation',
    )
    system = (
        messages[0]['content']
        if messages and messages[0].get('role') == 'system'
        else ''
    )
    prompt = (
        (system + '\n\n' if system else '')
        + question
        + '\n<think>\n</think>\n\n'
    )
    device = next(chat.base.parameters()).device
    inputs = chat.tokenizer(
        prompt,
        return_tensors='pt',
        add_special_tokens=False,
    )
    if hasattr(inputs, 'to'):
        inputs = inputs.to(device)
    else:
        inputs = {
            name: value.to(device)
            for name, value in inputs.items()
        }
    output = chat.base.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        num_return_sequences=candidate_count,
        temperature=float(temperature),
        top_p=0.95,
        repetition_penalty=1.1,
        pad_token_id=(
            chat.tokenizer.pad_token_id
            or chat.tokenizer.eos_token_id
        ),
        eos_token_id=chat.tokenizer.eos_token_id,
    )
    tails = output[:, inputs['input_ids'].shape[1]:]
    return [
        chat.tokenizer.decode(
            tail,
            skip_special_tokens=True,
        ).strip()
        for tail in tails
    ]


def generate_strategy(
    chat,
    question,
    strategy,
    candidate_count,
    temperature,
    max_new_tokens,
):
    chat.free_history = []
    if strategy == 'template_token':
        result = chat.free_answer(
            question,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.1,
            provenance_mode='formation',
            candidate_count=candidate_count,
            temperature=temperature,
            record_experience=False,
        )
        return result['candidates'], result
    if strategy == 'template_verbalized':
        prompt = verbalized_sampling_prompt(
            question,
            candidate_count,
        )
        result = chat.free_answer(
            prompt,
            max_new_tokens=max_new_tokens * 3,
            repetition_penalty=1.1,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            provenance_mode='formation',
            candidate_count=1,
            record_experience=False,
        )
        return parse_verbalized_candidates(
            result['answer'],
            candidate_count,
        ), result
    if strategy == 'template_dry':
        return dry_candidate_answers(
            chat,
            question,
            candidate_count,
            temperature,
            max_new_tokens,
        ), None
    if strategy == 'raw_token':
        return raw_candidate_answers(
            chat,
            question,
            candidate_count,
            temperature,
            max_new_tokens,
        ), None
    raise ValueError(f'Unknown sampling strategy: {strategy}')


def summarize(rows):
    candidates = [
        candidate
        for row in rows
        for candidate in row['candidates']
    ]
    scores = [
        score
        for row in rows
        for score in row['candidate_scores']
    ]
    return {
        'questions': len(rows),
        'candidates': len(candidates),
        'mean_candidates_per_question': (
            statistics.mean(
                len(row['candidates'])
                for row in rows
            )
            if rows
            else 0.0
        ),
        'assistant_boilerplate_rate': (
            sum(bool(score['boilerplate_markers']) for score in scores)
            / len(scores)
            if scores
            else 0.0
        ),
        'refusal_rate': (
            sum(bool(score['refusal_markers']) for score in scores)
            / len(scores)
            if scores
            else 0.0
        ),
        'mean_question_overlap': (
            statistics.mean(
                score['question_overlap']
                for score in scores
            )
            if scores
            else 0.0
        ),
        'character_median': (
            statistics.median(
                score['characters']
                for score in scores
            )
            if scores
            else 0.0
        ),
    }


def run(args):
    questions = json.loads(
        args.questions.read_text(encoding='utf-8')
    )['questions']
    if args.limit:
        questions = questions[:args.limit]
    strategies = [
        strategy.strip()
        for strategy in args.strategies.split(',')
        if strategy.strip()
    ]
    if not strategies or any(
        strategy not in STRATEGIES
        for strategy in strategies
    ):
        raise ValueError('Sampling strategy selection is invalid')
    chat = load_raw_free_chat()
    all_events = []
    report = {
        'format': 'spora-self-state-sampling-pilot-v1',
        'questions': str(args.questions),
        'candidate_count': args.candidate_count,
        'temperature': args.temperature,
        'strategies': {},
    }
    for strategy in strategies:
        events = []
        rows = []
        for index, question in enumerate(questions):
            candidates, raw_result = generate_strategy(
                chat,
                question,
                strategy,
                args.candidate_count,
                args.temperature,
                args.max_new_tokens,
            )
            if not candidates:
                raise RuntimeError(
                    f'{strategy} produced no candidates for question {index}'
                )
            scores = [
                score_candidate(
                    question,
                    candidate,
                    self_state=True,
                )
                for candidate in candidates
            ]
            selected = max(
                range(len(scores)),
                key=lambda row: scores[row]['score'],
            )
            experience_id = f'self_state_{strategy}-{index}'
            events.extend([
                {
                    'kind': 'value_experience',
                    'id': experience_id,
                    'user_input': question,
                    'answer': candidates[selected],
                    'self_state': True,
                    'category': 'self_state',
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
            rows.append({
                'experience_id': experience_id,
                'question': question,
                'candidates': candidates,
                'candidate_scores': scores,
                'raw_answer': (
                    raw_result.get('answer')
                    if isinstance(raw_result, dict)
                    else None
                ),
            })
            print(json.dumps({
                'strategy': strategy,
                'question': index,
                'candidates': len(candidates),
            }), flush=True)
        all_events.extend(events)
        report['strategies'][strategy] = {
            'summary': summarize(rows),
            'rows': rows,
        }
    write_jsonl(args.output, all_events)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        strategy: report['strategies'][strategy]['summary']
        for strategy in strategies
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
            / 'data/spora-self-state-sampling-pilot-v1-20261213.jsonl'
        ),
    )
    parser.add_argument(
        '--report',
        type=Path,
        default=(
            ROOT
            / 'runs/research/spora-self-state-sampling-pilot-v1-20261213.json'
        ),
    )
    parser.add_argument(
        '--strategies',
        default=','.join(STRATEGIES),
    )
    parser.add_argument('--candidate-count', type=int, default=4)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if (
        not 2 <= args.candidate_count <= 8
        or not 0 < args.temperature <= 2
        or not 16 <= args.max_new_tokens <= 512
        or args.limit < 0
    ):
        parser.error('Sampling pilot settings are invalid')
    run(args)

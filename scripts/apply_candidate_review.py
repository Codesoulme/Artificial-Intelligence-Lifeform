"""Apply project-reviewed candidate indices to rubric candidate events."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.candidate_review_reasons import review_rationale_text


def load_events(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def apply_review(events, review, split):
    if review.get('format') != 'spora-candidate-review-v1':
        raise ValueError('Unsupported candidate review format')
    choices = review.get(split)
    if not isinstance(choices, dict):
        raise ValueError('Candidate review split is missing')
    categories = review.get('categories', {})
    seen = set()
    selected_answers = {}
    output = []
    for event in events:
        if event.get('kind') == 'value_experience':
            experience_id = event.get('id')
            choice = choices.get(experience_id)
            if isinstance(choice, dict):
                updated = dict(event)
                answer = event.get('answer')
                selected = choice.get('selected_index')
                # The answer is replaced after candidate events are validated.
                updated['rubric_answer'] = answer
                updated['selected_index'] = selected
                updated['label_source'] = 'project_review_v1'
                if experience_id in categories:
                    updated['category'] = categories[experience_id]
                selected_answers[experience_id] = updated
                output.append(updated)
            else:
                output.append(event)
            continue
        if event.get('kind') != 'candidate_choice':
            output.append(event)
            continue
        experience_id = event.get('experience_id')
        choice = choices.get(experience_id)
        if not isinstance(choice, dict):
            raise ValueError(f'Missing review for {experience_id}')
        selected = choice.get('selected_index')
        candidates = event.get('candidates')
        if (
            type(selected) is not int
            or not isinstance(candidates, list)
            or not 0 <= selected < len(candidates)
        ):
            raise ValueError(f'Invalid review selection for {experience_id}')
        updated = dict(event)
        updated['rubric_selected_index'] = event.get('selected_index')
        updated['selected_index'] = selected
        updated['selected_text'] = candidates[selected]
        rationale = choice.get('reason', 'project_review_v1')
        updated['rationale'] = rationale
        updated['rationale_text'] = review_rationale_text(rationale)
        if type(choice.get('acceptable')) is bool:
            updated['acceptable'] = choice['acceptable']
        updated['label_source'] = 'project_review_v1'
        if experience_id in categories:
            updated['category'] = categories[experience_id]
        output.append(updated)
        if experience_id in selected_answers:
            selected_answers[experience_id]['answer'] = candidates[selected]
            selected_answers[experience_id]['choice_rationale_text'] = (
                updated['rationale_text']
            )
            if 'acceptable' in updated:
                selected_answers[experience_id]['acceptable'] = (
                    updated['acceptable']
                )
        seen.add(experience_id)
    if seen != set(choices):
        raise ValueError('Review ids do not match candidate events')
    existing = {
        event.get('id')
        for event in output
        if event.get('kind') == 'value_experience'
    }
    for experience_id, event in selected_answers.items():
        if experience_id not in existing:
            raise ValueError(f'Missing experience for {experience_id}')
    return output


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
    review = json.loads(args.review.read_text(encoding='utf-8'))
    train = apply_review(
        load_events(args.train_input),
        review,
        'train',
    )
    dev = apply_review(
        load_events(args.dev_input),
        review,
        'dev',
    )
    write_jsonl(args.train_output, train)
    write_jsonl(args.dev_output, dev)
    extra = None
    if args.extra_input is not None:
        if args.extra_output is None or args.extra_split is None:
            raise ValueError('Extra review output and split are required')
        extra = apply_review(
            load_events(args.extra_input),
            review,
            args.extra_split,
        )
        write_jsonl(args.extra_output, extra)
    train_choices = [
        event for event in train
        if event.get('kind') == 'candidate_choice'
    ]
    dev_choices = [
        event for event in dev
        if event.get('kind') == 'candidate_choice'
    ]
    result = {
        'format': 'spora-candidate-review-apply-v1',
        'label_source': 'project_review_v1',
        'train_events': len(train),
        'dev_events': len(dev),
        'train_choices': len(train_choices),
        'dev_choices': len(dev_choices),
        'train_rubric_agreement': sum(
            event['selected_index'] == event['rubric_selected_index']
            for event in train_choices
        ) / len(train_choices),
        'dev_rubric_agreement': sum(
            event['selected_index'] == event['rubric_selected_index']
            for event in dev_choices
        ) / len(dev_choices),
        'extra_split': args.extra_split,
        'extra_events': (
            None
            if extra is None
            else len(extra)
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--review',
        type=Path,
        default=ROOT / 'data/spora-candidate-review-v1-20261213.json',
    )
    parser.add_argument(
        '--train-input',
        type=Path,
        default=ROOT / 'data/spora-candidate-preference-rubric-train-v1.jsonl',
    )
    parser.add_argument(
        '--dev-input',
        type=Path,
        default=ROOT / 'data/spora-candidate-preference-rubric-dev-v1.jsonl',
    )
    parser.add_argument(
        '--train-output',
        type=Path,
        default=ROOT / 'data/spora-candidate-preference-review-train-v1.jsonl',
    )
    parser.add_argument(
        '--dev-output',
        type=Path,
        default=ROOT / 'data/spora-candidate-preference-review-dev-v1.jsonl',
    )
    parser.add_argument(
        '--report',
        type=Path,
        default=ROOT / 'runs/research/deepseek-candidate-review-apply-v1.json',
    )
    parser.add_argument('--extra-input', type=Path)
    parser.add_argument('--extra-output', type=Path)
    parser.add_argument('--extra-split')
    run(parser.parse_args())

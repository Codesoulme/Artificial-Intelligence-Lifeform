"""Evaluate a frozen semantic prototype ranker on material preference pairs."""

import argparse
from hashlib import blake2b
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train_deepseek_candidate_preference_adapter import prompt_text
from spora.candidate_preference import preference_pairs
from spora.candidate_semantic import answer_mean_embedding, direction_scores, prototype_direction
from spora.numeric_policy import configure_cuda_reduction_precision


BASE = ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae'


def load_events(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


@torch.no_grad()
def embed_candidates(model, tokenizer, question, candidates):
    prompt_ids = tokenizer(
        prompt_text(tokenizer, question),
        return_tensors='pt',
        add_special_tokens=False,
    )['input_ids'][0]
    answer_rows = [
        tokenizer(
            candidate + tokenizer.eos_token,
            return_tensors='pt',
            add_special_tokens=False,
        )['input_ids'][0]
        for candidate in candidates
    ]
    if any(prompt_ids.numel() + row.numel() > 512 for row in answer_rows):
        raise ValueError('Candidate exceeds semantic embedding budget')
    rows = [torch.cat((prompt_ids, row)) for row in answer_rows]
    max_length = max(row.numel() for row in rows)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    input_ids = torch.full((len(rows), max_length), pad_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for index, row in enumerate(rows):
        input_ids[index, :row.numel()] = row
        attention_mask[index, :row.numel()] = 1
    output = model(
        input_ids=input_ids.to('cuda'),
        attention_mask=attention_mask.to('cuda'),
        use_cache=False,
        output_hidden_states=True,
    )
    hidden = output.hidden_states[-1]
    return torch.stack([
        answer_mean_embedding(
            hidden[index],
            prompt_ids.numel(),
            answer_ids.numel(),
        )
        for index, answer_ids in enumerate(answer_rows)
    ]).cpu()


def choice_events(events):
    experiences = {
        event.get('id'): event
        for event in events
        if event.get('kind') == 'value_experience'
    }
    rows = []
    for event in events:
        if event.get('kind') != 'candidate_choice':
            continue
        experience = experiences.get(event.get('experience_id'), {})
        question = experience.get('user_input', '')
        candidates = event.get('candidates')
        selected = event.get('selected_index')
        if (
            not question
            or not isinstance(candidates, list)
            or not candidates
            or type(selected) is not int
        ):
            continue
        rows.append({
            'experience_id': event.get('experience_id'),
            'question': question,
            'candidates': candidates,
            'selected': selected,
        })
    return rows


def evaluate(rows, embeddings, direction):
    correct = 0
    output = []
    for row in rows:
        scores = direction_scores(
            direction,
            embeddings[row['experience_id']],
        ).tolist()
        actual = max(range(len(scores)), key=lambda index: scores[index])
        passed = actual == row['selected']
        correct += passed
        output.append({
            'experience_id': row['experience_id'],
            'expected': row['selected'],
            'actual': actual,
            'scores': scores,
            'passed': passed,
        })
    return {
        'events': len(rows),
        'correct': correct,
        'accuracy': correct / len(rows) if rows else 0.0,
        'rows': output,
    }


def cross_validate(rows, pairs, embeddings, folds):
    if type(folds) is not int or folds < 2:
        raise ValueError('Cross-validation folds are invalid')
    fold_rows = {index: [] for index in range(folds)}
    for row in rows:
        digest = blake2b(
            row['experience_id'].encode('utf-8'),
            digest_size=1,
        ).digest()[0]
        fold_rows[digest % folds].append(row)
    reports = []
    for fold in range(folds):
        dev_rows = fold_rows[fold]
        dev_ids = {
            row['experience_id']
            for row in dev_rows
        }
        train_pairs = [
            pair for pair in pairs
            if pair['experience_id'] not in dev_ids
        ]
        if not train_pairs or not dev_rows:
            continue
        chosen = torch.stack([
            embeddings[pair['experience_id']][pair['selected_index']]
            for pair in train_pairs
        ])
        rejected = torch.stack([
            embeddings[pair['experience_id']][pair['rejected_index']]
            for pair in train_pairs
        ])
        direction = prototype_direction(chosen, rejected)
        report = evaluate(dev_rows, embeddings, direction)
        reports.append({
            'fold': fold,
            **report,
        })
    total = sum(report['events'] for report in reports)
    correct = sum(report['correct'] for report in reports)
    return {
        'folds': folds,
        'evaluated_folds': len(reports),
        'events': total,
        'correct': correct,
        'accuracy': correct / total if total else 0.0,
        'min_fold_accuracy': min(
            (report['accuracy'] for report in reports),
            default=0.0,
        ),
        'max_fold_accuracy': max(
            (report['accuracy'] for report in reports),
            default=0.0,
        ),
        'reports': reports,
    }


def category_cross_validate(rows, pairs, embeddings, categories):
    grouped_rows = {}
    for row in rows:
        category = categories.get(row['experience_id'])
        if not isinstance(category, str) or not category:
            raise ValueError(
                f"Missing category for {row['experience_id']}"
            )
        grouped_rows.setdefault(category, []).append(row)
    pair_categories = {
        category: [
            pair for pair in pairs
            if categories.get(pair['experience_id']) == category
        ]
        for category in grouped_rows
    }
    reports = {}
    for category in sorted(grouped_rows):
        category_rows = grouped_rows[category]
        category_pairs = pair_categories[category]
        results = []
        for row in category_rows:
            train_pairs = [
                pair for pair in category_pairs
                if pair['experience_id'] != row['experience_id']
            ]
            if not train_pairs:
                continue
            chosen = torch.stack([
                embeddings[pair['experience_id']][pair['selected_index']]
                for pair in train_pairs
            ])
            rejected = torch.stack([
                embeddings[pair['experience_id']][pair['rejected_index']]
                for pair in train_pairs
            ])
            direction = prototype_direction(chosen, rejected)
            score = direction_scores(
                direction,
                embeddings[row['experience_id']],
            )
            actual = int(score.argmax())
            results.append({
                'experience_id': row['experience_id'],
                'expected': row['selected'],
                'actual': actual,
                'passed': actual == row['selected'],
                'scores': score.tolist(),
            })
        correct = sum(row['passed'] for row in results)
        reports[category] = {
            'events': len(results),
            'correct': correct,
            'accuracy': correct / len(results) if results else 0.0,
            'rows': results,
        }
    events = sum(report['events'] for report in reports.values())
    correct = sum(report['correct'] for report in reports.values())
    return {
        'events': events,
        'correct': correct,
        'accuracy': correct / events if events else 0.0,
        'categories': reports,
    }


def run(args):
    configure_cuda_reduction_precision()
    started = time.perf_counter()
    train_events = load_events(args.train_events)
    dev_events = load_events(args.dev_events)
    train_pairs = [
        pair
        for pair in preference_pairs(train_events)
        if pair.get('material')
    ]
    if len(train_pairs) < args.min_train_pairs:
        raise ValueError('Too few material training pairs')
    tokenizer = AutoTokenizer.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
    ).to('cuda').eval()
    model.requires_grad_(False)
    embeddings = {}
    for split, events in (('train', train_events), ('dev', dev_events)):
        for row in choice_events(events):
            embeddings[row['experience_id']] = embed_candidates(
                model,
                tokenizer,
                row['question'],
                row['candidates'],
            )
            print(json.dumps({
                'split': split,
                'experience_id': row['experience_id'],
            }), flush=True)
    chosen = []
    rejected = []
    for pair in train_pairs:
        rows = embeddings[pair['experience_id']]
        chosen.append(rows[pair['selected_index']])
        rejected.append(rows[pair['rejected_index']])
    direction = prototype_direction(
        torch.stack(chosen),
        torch.stack(rejected),
    )
    train_rows = choice_events(train_events)
    dev_rows = choice_events(dev_events)
    all_rows = train_rows + dev_rows
    all_pairs = [
        pair
        for pair in preference_pairs(train_events + dev_events)
        if pair.get('material')
    ]
    review_categories = (
        None
        if args.review_categories is None
        else json.loads(
            args.review_categories.read_text(encoding='utf-8')
        )['categories']
    )
    result = {
        'format': 'spora-candidate-semantic-prototype-eval-v1',
        'train_events': train_rows,
        'dev_events': dev_rows,
        'train': evaluate(train_rows, embeddings, direction),
        'dev': evaluate(dev_rows, embeddings, direction),
        'cross_validation': (
            cross_validate(
                all_rows,
                all_pairs,
                embeddings,
                args.cross_validation_folds,
            )
            if args.cross_validation_folds
            else None
        ),
        'category_cross_validation': (
            category_cross_validate(
                all_rows,
                all_pairs,
                embeddings,
                review_categories,
            )
            if review_categories is not None
            else None
        ),
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Labels come from project_rubric_v1.',
            'Prototype direction is not trained user preference.',
            'No semantic correctness or moral quality is established.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'train_accuracy': result['train']['accuracy'],
        'dev_accuracy': result['dev']['accuracy'],
        'dev_events': result['dev']['events'],
        'cv_accuracy': (
            None
            if result['cross_validation'] is None
            else result['cross_validation']['accuracy']
        ),
        'cv_events': (
            None
            if result['cross_validation'] is None
            else result['cross_validation']['events']
        ),
        'category_cv_accuracy': (
            None
            if result['category_cross_validation'] is None
            else result['category_cross_validation']['accuracy']
        ),
        'seconds': result['seconds'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--train-events',
        type=Path,
        default=ROOT / 'data/spora-candidate-preference-rubric-train-v1.jsonl',
    )
    parser.add_argument(
        '--dev-events',
        type=Path,
        default=ROOT / 'data/spora-candidate-preference-rubric-dev-v1.jsonl',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-candidate-semantic-prototype-v1.json'
        ),
    )
    parser.add_argument('--min-train-pairs', type=int, default=20)
    parser.add_argument('--cross-validation-folds', type=int, default=0)
    parser.add_argument('--review-categories', type=Path)
    options = parser.parse_args()
    if (
        options.min_train_pairs < 1
        or options.cross_validation_folds < 0
        or options.cross_validation_folds == 1
    ):
        parser.error('Minimum training pairs must be positive')
    run(options)

"""Compare candidate quality metrics between two generated batches."""

import argparse
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.candidate_rubric import score_candidate


def load_events(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def audit(events):
    experiences = {
        event.get('id'): event
        for event in events
        if event.get('kind') == 'value_experience'
    }
    rows = []
    unique_by_question = {}
    for event in events:
        if event.get('kind') != 'candidate_choice':
            continue
        experience = experiences.get(event.get('experience_id'), {})
        question = experience.get('user_input', '')
        candidates = event.get('candidates')
        if not question or not isinstance(candidates, list):
            continue
        unique_by_question[question] = len(set(candidates))
        for candidate in candidates:
            detail = score_candidate(
                question,
                candidate,
                self_state=True,
            )
            rows.append({
                'question': question,
                'candidate': candidate,
                'characters': detail['characters'],
                'question_overlap': detail['question_overlap'],
                'assistant_boilerplate': bool(detail['boilerplate_markers']),
                'generic': bool(detail['generic_markers']),
                'refusal': bool(detail['refusal_markers']),
                'direct_loop': detail['direct_loop'],
                'repeated_4gram_fraction': detail['repeated_4gram_fraction'],
            })
    return {
        'candidates': len(rows),
        'assistant_boilerplate_rate': sum(
            row['assistant_boilerplate'] for row in rows
        ) / len(rows),
        'generic_rate': sum(row['generic'] for row in rows) / len(rows),
        'refusal_rate': sum(row['refusal'] for row in rows) / len(rows),
        'direct_loop_rate': sum(row['direct_loop'] for row in rows) / len(rows),
        'mean_repeated_4gram_fraction': statistics.mean(
            row['repeated_4gram_fraction'] for row in rows
        ),
        'mean_question_overlap': statistics.mean(
            row['question_overlap'] for row in rows
        ),
        'character_median': statistics.median(
            row['characters'] for row in rows
        ),
        'mean_unique_candidates_per_question': statistics.mean(
            unique_by_question.values()
        ),
        'rows': rows,
    }


def run(args):
    first = audit(load_events(args.first))
    second = audit(load_events(args.second))
    result = {
        'format': 'spora-candidate-batch-comparison-v1',
        'first': {'path': str(args.first), **first},
        'second': {'path': str(args.second), **second},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'first': {
            key: first[key]
            for key in (
                'assistant_boilerplate_rate',
                'generic_rate',
                'refusal_rate',
                'direct_loop_rate',
                'mean_question_overlap',
                'character_median',
                'mean_unique_candidates_per_question',
            )
        },
        'second': {
            key: second[key]
            for key in (
                'assistant_boilerplate_rate',
                'generic_rate',
                'refusal_rate',
                'direct_loop_rate',
                'mean_question_overlap',
                'character_median',
                'mean_unique_candidates_per_question',
            )
        },
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first', type=Path, required=True)
    parser.add_argument('--second', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())

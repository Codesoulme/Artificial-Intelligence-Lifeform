"""Summarize reviewed candidate selections with manual acceptance flags."""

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


def summarize(events):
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
        candidates = event.get('candidates', [])
        selected = event.get('selected_index')
        if (
            not question
            or not isinstance(candidates, list)
            or type(selected) is not int
            or not 0 <= selected < len(candidates)
        ):
            continue
        detail = score_candidate(
            question,
            candidates[selected],
            self_state=experience.get('self_state') is True,
        )
        rows.append({
            'experience_id': event.get('experience_id'),
            'question': question,
            'selected_index': selected,
            'selected_text': candidates[selected],
            'rubric_agreement': (
                selected == event.get('rubric_selected_index')
            ),
            'acceptable': (
                event.get('acceptable')
                if type(event.get('acceptable')) is bool
                else None
            ),
            'boilerplate': bool(detail['boilerplate_markers']),
            'refusal': bool(detail['refusal_markers']),
            'generic': bool(detail['generic_markers']),
            'characters': detail['characters'],
            'question_overlap': detail['question_overlap'],
        })
    acceptable = [
        row for row in rows
        if row['acceptable'] is True
    ]
    unacceptable = [
        row for row in rows
        if row['acceptable'] is False
    ]
    return {
        'events': len(rows),
        'acceptable': len(acceptable),
        'unacceptable': len(unacceptable),
        'acceptance_unknown': len(rows) - len(acceptable) - len(unacceptable),
        'acceptable_rate': (
            len(acceptable) / (len(acceptable) + len(unacceptable))
            if acceptable or unacceptable
            else None
        ),
        'rubric_agreement': (
            sum(row['rubric_agreement'] for row in rows) / len(rows)
            if rows
            else 0.0
        ),
        'selected_boilerplate_rate': (
            sum(row['boilerplate'] for row in rows) / len(rows)
            if rows
            else 0.0
        ),
        'selected_refusal_rate': (
            sum(row['refusal'] for row in rows) / len(rows)
            if rows
            else 0.0
        ),
        'selected_generic_rate': (
            sum(row['generic'] for row in rows) / len(rows)
            if rows
            else 0.0
        ),
        'selected_character_median': (
            statistics.median(row['characters'] for row in rows)
            if rows
            else 0.0
        ),
        'selected_mean_question_overlap': (
            statistics.mean(
                row['question_overlap']
                for row in rows
            )
            if rows
            else 0.0
        ),
        'rows': rows,
    }


def run(args):
    result = {
        'format': 'spora-reviewed-candidate-summary-v1',
        'input': str(args.input),
        **summarize(load_events(args.input)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        key: result[key]
        for key in (
            'events',
            'acceptable',
            'acceptable_rate',
            'rubric_agreement',
            'selected_boilerplate_rate',
            'selected_refusal_rate',
            'selected_mean_question_overlap',
        )
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())

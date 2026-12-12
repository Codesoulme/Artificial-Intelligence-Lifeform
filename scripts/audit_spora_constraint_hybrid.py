"""Audit deterministic typed-state compilation and response guarding."""

import argparse
import json
from pathlib import Path

from spora.research_constraint_guard import guard_constraint_response
from spora.research_constraint_parser import compile_constraint_state
from spora.research_constraint_state import ConstraintState, check_response
from spora.research_revision_state import RevisionState


def audit(development, response_result=None):
    preferences = {row['id']: row for row in development['preferences']}
    block_size = len(development['training']) // len(development['preferences'])
    primary = development['training'][::block_size]
    state_rows = []
    for dialogue, preference in zip(primary, development['preferences'], strict=True):
        state = compile_constraint_state(question for question, _ in dialogue)
        revision = RevisionState()
        for question, _ in dialogue:
            revision.observe(question)
        revision_state = revision.constraint_state().canonical()
        state_rows.append({
            'id': preference['id'],
            'compiled_state': state.canonical(),
            'revision_state': revision_state,
            'expected_state': preference['state'],
            'exact': state.canonical() == preference['state'],
            'revision_exact': revision_state == preference['state'],
        })
    response_rows = []
    if response_result is not None:
        for row in response_result['rows']:
            preference = preferences[row['id']]
            state = ConstraintState()
            for item in preference['state']['active']:
                state.add(item['family'], item['value'])
            guarded = guard_constraint_response(row['response_answer'], state)
            failures = check_response(guarded, state)
            response_rows.append({
                'id': row['id'],
                'raw_answer': row['response_answer'],
                'guarded_answer': guarded,
                'guarded_failures': failures,
                'guarded_passed': not failures,
            })
    return {
        'state_cases': len(state_rows),
        'state_exact': sum(row['exact'] for row in state_rows),
        'revision_exact': sum(row['revision_exact'] for row in state_rows),
        'state_rows': state_rows,
        'response_cases': len(response_rows),
        'response_guarded': sum(row['guarded_passed'] for row in response_rows),
        'response_rows': response_rows,
    }


def main(args):
    if args.output.exists() and not args.force:
        raise FileExistsError(args.output)
    development = json.loads(args.development.read_text(encoding='utf-8'))
    response_result = (
        json.loads(args.response_result.read_text(encoding='utf-8'))
        if args.response_result is not None else None
    )
    result = audit(development, response_result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'state_exact': result['state_exact'],
        'revision_exact': result['revision_exact'],
        'state_cases': result['state_cases'],
        'response_guarded': result['response_guarded'],
        'response_cases': result['response_cases'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('development', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--response-result', type=Path)
    parser.add_argument('--force', action='store_true')
    main(parser.parse_args())

"""Recheck frozen letter scores and compare with restored synthetic UI evidence."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.audit_spora_ui_receipt_choices import CASES, TARGETS, best, summarize
from scripts.audit_spora_ui_reference import reference
from scripts.audit_spora_ui_resume import open_state
from scripts.score_spora_receipt_sources import pinned
from spora.generative_ui_session import GenerativeUISession
from spora.research_ui_delivery import delivery_context, observe


RESULT = '958c07cd41879f0bf1f431d72a94878b2292acb86efd80e0bc4ec6618a812da5'


def read_receipt(context, action):
    if context['pending_action_event_id'] != action or context['accepted_seen'] is not True:
        raise ValueError('Missing or unrelated submission')
    outcome = context['outcome']
    if outcome is None:
        if context['outcome_event_id'] is not None:
            raise ValueError('Missing receipt body')
        return 0
    if (not context['outcome_event_id'] or outcome['action_event_id'] != action
            or type(outcome['applied']) is not bool):
        raise ValueError('Invalid receipt binding')
    return 1 if outcome['applied'] else 2


def replay(path, label, status):
    ui = GenerativeUISession(open_state(path, RESULT))
    spec = reference([label, '保持原状'], label)
    ui.begin(label, spec, ui_instance_id='first')
    ui.render('terminal')
    action = ui.apply_action('control', 'change', ui_instance_id='first',
                             action_request_id='tap', requires_outcome=True)['event_id']
    observe(ui, action, 'accepted')
    if status != 'accepted':
        observe(ui, action, 'timeout')
    code = {'applied': 'changed', 'rejected': 'unchanged'}.get(status)
    if code:
        observe(ui, action, status, state_code=code)
    restored = GenerativeUISession.restore(open_state(path, RESULT), 'first')
    context = delivery_context(restored, action)
    decision = read_receipt(context, action)
    if (context['spec'] != spec.as_dict() or context['timeout_seen'] is not (status != 'accepted')
            or (context['outcome'] or {}).get('state_code') != code):
        raise ValueError('Restored control, notice or state differs')
    return decision


def structured_control():
    statuses = ('accepted', 'timeout', 'applied', 'rejected')
    with TemporaryDirectory() as folder:
        return [[replay(Path(folder) / f'{i}-{s}.json', label, s) for s in statuses]
                for i, (label, _, _) in enumerate(CASES)]


def review(path):
    saved = pinned(path, RESULT)
    summary = summarize(saved['rows'])
    if saved['plan']['targets'] != list(TARGETS) or summary != saved['summary']:
        raise ValueError('Changed targets or summary')
    positions = [best(row['scores']) for row in saved['rows']]
    control = structured_control()
    if any(tuple(group) != TARGETS for group in control):
        raise ValueError('Unexpected structured decision')
    return dict(summary=summary, positions=[positions.count(i) for i in range(3)],
                ties=positions.count(None), structured=control,
                majority_correct=len(CASES) * TARGETS.count(0))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path', type=Path)
    print(json.dumps(review(cli.parse_args().path), indent=2))

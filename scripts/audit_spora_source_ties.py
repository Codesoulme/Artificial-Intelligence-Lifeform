"""CPU-only, synthetic effective-time selection and journal replay audit."""
import argparse
import json
from pathlib import Path

import torch

from scripts.deepseek_spora_runtime_chat import SporaChat, _select_effective_memory_event
from scripts.open_base_baseline import INDIVIDUAL, INDIVIDUAL_SHA, ROOT, sha
from scripts.spora_event_scan_selector import select_event
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.growing import load, query, save
from spora.internal_memory import (
    enable_event_key_index, enable_independent_provenance, read_provenance_batch,
)
from spora.language_training import frozen_digest
from spora.structural_journal import ensure_journal, journal_path, load_journal


TIE = 'equal_effective_time_source_tie'
PENDING = 'unresolved_factual_observation'


def cases():
    for first, second in ((('direct', 1), ('report', 3)), (('report', 3), ('direct', 1))):
        for name, quality, decision, expected in (
            ('accepted', 1., None, TIE),
            ('pending', .8, None, PENDING),
            ('confirmed', .8, 'confirm', TIE),
            ('rejected', .8, 'reject', 0),
        ):
            yield first[0] + '-' + name, first, second, quality, decision, expected
        yield first[0] + '-same-class', first, (first[0], second[1]), 1., None, 2
        yield first[0] + '-repeat', first, (second[0], first[1]), 1., None, 0


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f'{label}: got {actual!r}, expected {expected!r}')


def measure(chat, observations, expected, deferred):
    model, state = chat.organism, chat.state
    keys = torch.tensor([row[0] for row in observations])
    times = torch.arange(len(observations))
    values = query(model, state, keys, torch.ones_like(keys), times).argmax(-1).tolist()
    check('historical values', values, [row[1] for row in observations])
    provenance = read_provenance_batch(model, state, list(zip(keys.tolist(), times.tolist())))
    for index, (row, obs) in enumerate(zip(provenance, observations, strict=True)):
        check(f'provenance {index}', (row['source'], row['valid_at']), (obs[2], obs[4]))
    actions = [row['action'] for row in provenance]
    check('other writes', actions[:2] + actions[3:], ['new', 'new', 'correct'])
    if observations[0][1] == observations[2][1]:
        if actions[2] not in ('repeat', 'support'):
            raise ValueError(f'Unexpected duplicate write: {actions}')
    else:
        check('second write', actions[2], 'defer' if deferred else 'correct')

    def latest(key, at, known_by=None):
        return select_event(model, state, key, 'effective_latest', as_of=at, known_by=known_by)

    readings = {
        'before': (latest(1, 0, 1), 0),
        'at_arrival': (latest(1, 0, 2), PENDING if deferred else expected),
        'retrospective': (latest(1, 0), expected),
        'past': (_select_effective_memory_event(model, state, 1, 'past'), expected),
        'later': (_select_effective_memory_event(model, state, 1, 'later'),
                  PENDING if expected == PENDING else 3),
        'other_entity': (latest(2, 3), 1),
    }
    results = {}
    for name, (selection, target) in readings.items():
        if isinstance(target, int):
            check(name, (selection['status'], selection.get('event_time')),
                  ('experimental_candidate', target))
        else:
            check(name, (selection['status'], selection.get('reason')), ('abstain', target))
            if target == TIE:
                check(name, selection['events'], [0, 2])
                check(name, selection['sources'], [observations[i][2] for i in (0, 2)])
                check(name, selection['effective_time'], 0)
        results[name] = selection
    return {'actions': actions, 'values': values, 'readings': results,
            'state_sha256': frozen_digest(model, state)}


@torch.no_grad()
def audit(output, reopen):
    torch.set_num_threads(2)
    check('trained individual', sha(INDIVIDUAL), INDIVIDUAL_SHA)
    base = output / 'fresh.pt'
    if not reopen:
        output.mkdir(parents=True, exist_ok=False)
        model, _, _ = load(INDIVIDUAL, 'cpu')
        state = enable_event_key_index(model, fresh_controlled_state(model))
        save(base, model, enable_independent_provenance(model, state))
    digest = sha(base)
    result = {'individual_sha256': INDIVIDUAL_SHA, 'base_sha256': digest, 'cases': {}}
    fixtures = list(cases())
    for tag, first, second, quality, decision, expected in (reversed(fixtures) if reopen else fixtures):
        model, state, _ = load(base, 'cpu')
        chat = SporaChat(None, None, None, model.eval(), state, (None,) * 5)
        # Each branch has its own journal, all pinned to the same empty state.
        branch = output / tag
        observations = [(1, first[1], first[0], 1., 0), (2, 2, 'direct', 1., 1),
                        (1, second[1], second[0], quality, 0), (1, 4, 'direct', 1., 3)]
        if not reopen:
            chat.working_checkpoint_path = base
            chat.structural_checkpoint_sha256 = digest
            chat.structural_journal_path = ensure_journal(branch, digest)
            chat._working_sha256 = sha(chat.structural_journal_path)
            for obs in observations:
                chat.observe_sourced(*obs)
            if decision:
                chat.resolve_historical(1, 2, value=second[1], valid_at=0, decision=decision)
        journal = load_journal(journal_path(branch), digest)
        check(tag, journal['event_count'], len(observations) + int(bool(decision)))
        if reopen:
            for entry in journal['events']:
                chat.replay_structural_journal_event(entry['event'])
        record = measure(chat, observations, expected, quality < 1.)
        check(tag, record['actions'], [item['event']['action'] for item in journal['events'][:4]])
        check(tag, sha(journal_path(branch)), journal['digest'])
        result['cases'][tag] = dict(record, journal_sha256=journal['digest'])
    check('unchanged base', sha(base), digest)
    check('unchanged individual', sha(INDIVIDUAL), INDIVIDUAL_SHA)
    if reopen:
        original = json.loads((output / 'result.json').read_text(encoding='utf8'))
        for key, value in result.items():
            check(key, value, original[key])
    path = output / ('reopened.json' if reopen else 'result.json')
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding='utf8')
    print(path, sha(path), len(fixtures), 'cases')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reopen', action='store_true')
    args = parser.parse_args()
    audit(ROOT / 'runs' / args.output, args.reopen)

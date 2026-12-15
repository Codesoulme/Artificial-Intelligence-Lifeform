"""Replay saved synthetic decisions on both sides of a process restart."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts import audit_spora_ui_reference as host


def open_state(path, digest):
    return host.LearnedRevisionState(host.RevisionState(), None, None, None,
                                     state_path=path, head_sha256=digest)


def replay(source, folder, *, resume):
    raw = source.read_bytes()
    digest = sha256(raw).hexdigest()
    record = json.loads(raw)
    if record['format'] != 'spora-ui-reference-v1' or record['synthetic'] is not True:
        raise ValueError('Expected a synthetic reference record')
    rows = {r['case']: r for r in record['rows']}
    checked = []
    for i, branch in enumerate(record['branches']):
        if 'events' not in branch:
            continue
        row = rows[branch['case']]
        states = host.STATES[row['case'].split('-')[0]]
        state_code = f"state-{states.index(branch['status'])}"
        path = folder / f'ui-{i}.json'
        store = open_state(path, digest)
        if not resume:
            session = host.GenerativeUISession(store)
            spec = host.reference(row['buttons'], branch['initial'])
            session.begin(row['question'], spec, ui_instance_id='first')
            if host.render_terminal_ui(spec) != branch['rendered']:
                raise ValueError('Initial render mismatch')
            session.render('terminal-markdown-v1')
            action = session.apply_action('control', 'change', ui_instance_id='first',
                                          action_request_id='sim', requires_outcome=True)
            session.record_outcome(action['event_id'], applied=branch['accepted'], state_code=state_code)
            continue

        session = host.GenerativeUISession.restore(store, 'first')
        context = session.model_context()
        clicked = context['pending_action']
        event = branch['events'][2]
        if (event['kind'] != 'ui.action' or store.state.ledger_event_count != 4
                or not clicked or any(event['payload'][k] != v for k, v in clicked.items())):
            raise ValueError('Restored action mismatch')
        outcome = context['outcome']
        if (not context['requires_outcome'] or not outcome or not context['outcome_event_id']
                or outcome['action_event_id'] != context['pending_action_event_id']
                or outcome['applied'] is not branch['accepted'] or outcome['state_code'] != state_code):
            raise ValueError('Restored outcome mismatch')
        expected = row['buttons'][1 - states.index(branch['status'])]
        if branch['expected'] != expected:
            raise ValueError('Wrong expected action for the recorded state')
        choice = branch['prediction']['choice']
        if choice == branch['expected']:
            spec = host.reference(row['buttons'], choice)
            revised = session.revise(branch['question'], spec, ui_instance_id='second')
            if (revised['payload']['parent_action_event_id'] != context['pending_action_event_id']
                    or revised['payload']['outcome_event_id'] != context['outcome_event_id']
                    or host.render_terminal_ui(spec) != branch['final']):
                raise ValueError('Revision mismatch')
            session.render('terminal-markdown-v1')
        final = host.GenerativeUISession.restore(open_state(path, digest), 'first')
        if (final.model_context() != session.model_context()
                or store.state.ledger_event_count != len(branch['events']) + 1
                or bool(final.current.state_version) != branch['success']):
            raise ValueError('Restart diverged from uninterrupted run')
        checked.append({'case': row['case'], 'accepted': outcome['applied'], 'state_code': state_code,
                        'revised': bool(final.current.state_version)})
    if resume and (not checked or len(checked) != record['summary']['entered']):
        raise ValueError('Incomplete replay')
    return checked


def run(source, output):
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory() as directory:
        subprocess.run([sys.executable, '-X', 'utf8', '-m', 'scripts.audit_spora_ui_resume',
                        str(source.resolve()), directory, '--prepare'], check=True,
                       cwd=Path(__file__).resolve().parents[1], timeout=120)
        checked = replay(source, Path(directory), resume=True)
    result = {'format': 'spora-ui-resume-v2', 'source_sha256': sha256(source.read_bytes()).hexdigest(),
              'script_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Replay of saved selections, no new model inference', 'rows': checked}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2)
    print(len(checked), 'restored,', sum(r['revised'] for r in checked), 'revised')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        replay(args.source, args.output, resume=False)
    else:
        run(args.source, args.output)

"""Compare live and cold-start inference on synthetic UI outcome ledgers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.audit_spora_ui_resume import host, open_state


probe = host.experiment.probe


def requests():
    for row in probe.requests('fresh', host.experiment.FRESH):
        if row['case'].split('-')[0] in host.STATES and row['expected'] != probe.TEXT:
            yield row


def make_decider():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    train = list(probe.requests('train', probe.TRAIN))
    layer = probe.LAYERS.index(21)
    vectors = probe.capture(model, tokenizer, train)[:, :, layer]

    def decide(question, buttons):
        item = {'question': question, 'buttons': buttons, 'split': 'revision'}
        features = probe.capture(model, tokenizer, [item])[:, :, layer]
        return probe.predict(torch.cat([vectors, features]), train + [item])[-1]

    return decide, WEIGHT_SHA


def observe(session, buttons, states):
    context = session.model_context()
    receipt = context['outcome']
    if (not context['requires_outcome'] or not receipt or not context['outcome_event_id']
            or receipt['action_event_id'] != context['pending_action_event_id']):
        raise ValueError('Missing bound outcome')
    action = context['pending_action']['declared_payload']['intent']
    label = buttons[('option-0', 'option-1').index(action)]
    if host.render_terminal_ui(session.current.spec) != f'[{label}]':
        raise ValueError('Action does not match displayed button')
    status = states[('state-0', 'state-1').index(receipt['state_code'])]
    outcome = '生效' if receipt['applied'] else '未生效'
    question = f'上次按了{label}，操作{outcome}。现在{status}。给我一个能切换当前状态的按钮。'
    return question, label, status, receipt['applied']


def prepare(store, row, initial, applied, actual):
    session = host.GenerativeUISession(store)
    session.begin(row['question'], host.reference(row['buttons'], initial), ui_instance_id='first')
    session.render('terminal-markdown-v1')
    click = session.apply_action('control', 'change', ui_instance_id='first',
                                 action_request_id='sim', requires_outcome=True)
    session.record_outcome(click['event_id'], applied=applied, state_code=f'state-{actual}')
    return session


def evaluate(folder, decide, digest, *, restart):
    results = []
    for row in requests():
        buttons = row['buttons']
        states = host.STATES[row['case'].split('-')[0]]
        initial = decide(row['question'], buttons)['choice']
        if initial != row['expected']:
            results.append({'case': row['case'], 'initial': initial, 'blocked': 'initial'})
            continue
        for override in (False, True):
            for applied in (False, True):
                index = buttons.index(initial)
                actual = index if applied != override else 1 - index
                path = folder / f"{row['case']}-{int(override)}-{int(applied)}.json"
                store = open_state(path, digest)
                session = (host.GenerativeUISession.restore(store, 'first') if restart else
                           prepare(store, row, initial, applied, actual))
                question, label, status, observed = observe(session, buttons, states)
                prediction = decide(question, buttons)
                if (label, status, observed) != (initial, states[actual], applied):
                    raise ValueError('Unexpected simulated outcome')
                expected = buttons[1 - actual]
                correct = prediction['choice'] == expected
                if restart and correct:
                    spec = host.reference(buttons, prediction['choice'])
                    session.revise(question, spec, ui_instance_id='second')
                    session.render('terminal-markdown-v1')
                    if host.render_terminal_ui(spec) != f'[{expected}]':
                        raise ValueError('Wrong revision')
                store.state.verify_event_ledger()
                if store.state.ledger_event_count != (6 if restart and correct else 4):
                    raise ValueError('Unexpected UI write')
                results.append({'case': row['case'], 'initial': initial, 'question': question,
                                'applied': observed, 'override': override, 'status': status,
                                'expected': expected, 'prediction': prediction, 'correct': correct})
    return results


def compare(live, cold):
    pairs = []
    for a, b in zip(live, cold, strict=True):
        if any(a.get(k) != b.get(k) for k in set(a) | set(b) if k not in ('prediction', 'correct')):
            raise ValueError('Different restart inputs')
        if 'prediction' in a:
            pairs.append((a, b))
    if not pairs:
        raise ValueError('No eligible requests')
    summary = {'blocked_initial': len(cold) - len(pairs), 'entered': len(pairs),
               'agree': sum(a['prediction']['choice'] == b['prediction']['choice'] for a, b in pairs),
               'live_correct': sum(a['correct'] for a, b in pairs),
               'cold_correct': sum(b['correct'] for a, b in pairs)}
    for name, group in [('normal', False), ('intervened', True)]:
        for change in (True, False):
            rows = [b for a, b in pairs if b['override'] == group
                    and (b['expected'] != b['initial']) == change]
            key = name + ('_switch' if change else '_retain')
            summary[key] = {'total': len(rows), 'correct': sum(r['correct'] for r in rows)}
    return summary


def run(output):
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        subprocess.run([sys.executable, '-X', 'utf8', '-m', 'scripts.audit_spora_ui_restart',
                        directory, '--prepare'], check=True,
                       cwd=Path(__file__).resolve().parents[1], timeout=600)
        decide, digest = make_decider()
        cold = evaluate(folder, decide, digest, restart=True)
        # Read the continuous run only after every cold decision has been made.
        live = json.loads((folder / 'live.json').read_bytes())
    summary = compare(live, cold)
    record = {'format': 'spora-ui-restart-v1', 'base_sha256': digest,
              'scripts': {Path(p).name: sha256(Path(p).read_bytes()).hexdigest() for p in
                          (__file__, host.__file__, probe.__file__, host.experiment.__file__)},
              'synthetic': True, 'live': live, 'cold': cold, 'summary': summary}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(record, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        decide, digest = make_decider()
        with (args.output / 'live.json').open('x', encoding='utf-8') as file:
            json.dump(evaluate(args.output, decide, digest, restart=False), file, allow_nan=False)
    else:
        run(args.output)

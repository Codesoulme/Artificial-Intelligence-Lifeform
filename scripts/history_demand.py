"""Measure lazy midpoint recovery through two frozen readers, without generation."""
from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from scripts import history_page_binding as bound
from scripts import history_prefix_replay as replay
from scripts import history_reader_residual as reader_audit


COLUMN = 40
CHANGES = dict(baseline=None, target=COLUMN, later=COLUMN + 4, peer=COLUMN + 5)
REGRESSION = '266f78da136b408efea8ca5569866b5ca8560286492b1c4dba1258f8b4b62735'
SPLIT_LABELS = ('group-0-reverse', 'group-2-forward', 'group-2-reverse', 'group-3-forward')


def split_reference(root, probe, model):
    raw = (root / 'bindings.json').read_bytes()
    if sha256(raw).hexdigest() != REGRESSION:
        raise bound.UnboundPage('Original manifest mismatch')
    manifest = json.loads(raw)
    original = {name: order for name, order, _ in replay.holdout_cases(probe, model)}
    if set(original) != set(manifest):
        raise bound.UnboundPage('Unexpected original case set')
    for name in SPLIT_LABELS:
        replay.archive(root, name, original[name], None, probe.PINS[0], manifest[name])
    return {name: original[name] for name in SPLIT_LABELS}, manifest


def check_pairs(manifest, reference):
    for name in SPLIT_LABELS:
        ref = reference[name]
        if manifest[f'{name}-baseline'] != ref:
            raise bound.UnboundPage('Baseline differs from the original writes')
        for arm in CHANGES:
            entry = manifest[f'{name}-{arm}']
            if any(entry['receipts'].get(n) != ref['receipts'][n] for n in ('8', '32')):
                raise bound.UnboundPage('Changed prefix in suffix experiment')


def orders(probe, model):
    used = set(probe.KEYS) | set(range(16))
    for _, order, _ in replay.holdout_cases(probe, model):
        used.update(order)
    keys = sorted(set(range(model.config.key_count)) - used)[:8]
    if keys != [36, 37, 38, 39, 40, 41, 43, 44]:
        raise ValueError('Registered keys changed')
    for i in range(2):
        group = keys[4*i:4*i+4]
        yield f'{i}-forward', group
        yield f'{i}-reverse', group[::-1]


def event(order, t, *, change):
    row = replay.holdout_event(order, t)
    if t == CHANGES[change]:
        row['value'] = (row['value'] + 4) % 8
    return row


def prepare_page(root, probe, model, name, order, change, entry):
    start = perf_counter()
    rows, _ = replay.archive(root, name, order, change, probe.PINS[0], entry, event_fn=event)
    tails = {n: rows[n - 1]['sha256'] for n in (replay.SPLIT, replay.END)}
    verified = perf_counter()
    state, full = replay.restore(probe, model, rows, replay.END)
    ready = perf_counter()
    restores = []

    def midpoint():
        since = perf_counter()
        pair = replay.restore(probe, model, rows, replay.SPLIT)[1]
        restores.append(perf_counter() - since)
        return pair

    selected, route = replay.full_first({replay.END: full}, entry['receipts'], tails,
                                        restore_midpoint=midpoint)
    solved = perf_counter()
    if len(restores) != int(route != 'full'):
        raise ValueError('Unexpected replay count')
    page, rev = full
    key = rev['keys'][COLUMN]
    if key != order[0]:
        raise bound.UnboundPage('Wrong suffix entity')
    timing = dict(journal=verified-start, full=ready-verified, midpoint=sum(restores),
                  solve=solved-ready-sum(restores))
    return rows, state, page, key, selected, route, len(restores), timing


def measure(root, probe, model, reader, hidden, name, order, change, entry):
    start = perf_counter()
    rows, state, page, key, selected, route, restores, timing = prepare_page(
        root, probe, model, name, order, change, entry)
    solved = perf_counter()
    current = SimpleNamespace(current=state.current,
                              current_addresses=[s.current_basis[key:key+1] for s in model.memories])
    outputs = reader_audit.read_column(reader, current, page, selected, route == 'raw', hidden, COLUMN)
    end = perf_counter()
    timing.update(readers=end-solved, total=end-start)
    # Reconstruct the scoring targets only after the reader intervention has finished.
    values = torch.tensor([row['event']['value'] for row in rows]) + model.config.value_start
    targets = [site.target(model.embedding(values)).T.double() for site in model.memories]
    raw = [m.double() @ k.double() for m, _, k in page]
    metrics = dict(route=route, restores=restores, raw=replay.errors(raw, targets),
                   selected=replay.errors(selected, targets))
    return metrics, timing, dict(key=key, fallback=route == 'raw', residuals=outputs)


@torch.no_grad()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--split-reference', type=Path, help='Replay the four known split cases as matched arms')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--record', action='store_true')
    mode.add_argument('--verify', metavar='MANIFEST_SHA256')
    mode.add_argument('--regression', action='store_true', help='Time all eight original holdout pages')
    args = parser.parse_args()
    if args.split_reference and args.regression:
        parser.error('Use --split-reference with --record or --verify')
    if torch.version.cuda is not None:
        raise RuntimeError('CPU-only torch required')
    torch.set_num_threads(1)
    from scripts import probe_spora_history_intervention as probe
    from scripts.deepseek_spora_delayed_fact_audit import load_individual_from_verified_checkpoint
    path = args.root / 'bindings.json'
    reader_audit.pinned.checked(probe.CHECKPOINT, probe.PINS[0])
    model, _ = load_individual_from_verified_checkpoint(probe.CHECKPOINT)
    model.eval().requires_grad_(False)
    if model.config.current_address != 'orthogonal':
        raise ValueError('Unexpected address configuration')
    if args.regression:
        groups = {}
        cases = {name: (order, arm) for name, order, arm in replay.holdout_cases(probe, model)}
    else:
        if args.split_reference:
            groups, reference = split_reference(args.split_reference, probe, model)
        else:
            groups = dict(orders(probe, model))
        cases = {f'{label}-{arm}': (order, arm) for label, order in groups.items() for arm in CHANGES}
    if args.record:
        args.root.mkdir(exist_ok=False)
        manifest = {name: bound.record(args.root, probe, model, name, order,
                                       make_event=partial(event, change=arm))
                    for name, (order, arm) in cases.items()}
        if args.split_reference:
            check_pairs(manifest, reference)
        with path.open('xb') as stream:
            stream.write(json.dumps(manifest, sort_keys=True, allow_nan=False).encode())
        print(bound.journal.file_sha256(path))
        return
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != (REGRESSION if args.regression else args.verify):
        raise bound.UnboundPage('Write manifest mismatch')
    manifest = json.loads(raw)
    if set(manifest) != set(cases):
        raise bound.UnboundPage('Unexpected case set')
    if args.split_reference:
        check_pairs(manifest, reference)
    reader = reader_audit.load_reader(probe.CHECKPOINT)
    hidden = reader_audit.hidden_inputs(reader.hidden_width)
    pages, timings, contrasts = {}, {}, {}
    outputs = {}
    for name, (order, arm) in cases.items():
        pages[name], timings[name], outputs[name] = measure(
            args.root, probe, model, reader, hidden, name, order, arm, manifest[name])
    for label in groups:
        if len({pages[f'{label}-{arm}']['route'] for arm in CHANGES}) != 1:
            raise ValueError('Matched cases took different numerical routes')
        contrasts[label] = {arm: reader_audit.contrast(outputs[f'{label}-baseline'], outputs[f'{label}-{arm}'])
                            for arm in CHANGES if arm != 'baseline'}
    print(json.dumps(dict(pages=pages, contrasts=contrasts, seconds=timings), sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()

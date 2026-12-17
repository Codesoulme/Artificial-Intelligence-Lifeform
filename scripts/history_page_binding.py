"""Bind fresh synthetic page reads to observed writes. No runtime integration."""
import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import history_page_stability as study
from spora import structural_journal as journal
from spora.research_bound_feature_memory import projection_digest


PREFIXES = (8, 32, 64)
ORDERS = {'forward': (7, 8, 9, 11), 'reverse': (11, 9, 8, 7)}


class UnboundPage(ValueError):
    pass


def fingerprint(record):
    return sha256(json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def binding(page, revision):
    layers = []
    for layer, (matrix, prior, addresses) in zip(study.LAYERS, page, strict=True):
        if addresses.shape[1] != revision['cursor']:
            raise UnboundPage('Wrong address count')
        layers.append(dict(layer=layer, matrix=projection_digest(matrix), prior=projection_digest(prior),
                           addresses=projection_digest(addresses)))
    return fingerprint(dict(format='history-page-binding-v1', revision=revision, layers=layers))


def checked_read(page, revision, expected):
    if not expected:
        raise UnboundPage('Missing write binding')
    # The solver consumes the same private copies that were checked, not a second fetch.
    revision = deepcopy(revision)
    snapshot = [tuple(x.detach().clone() for x in site) for site in page]
    if binding(snapshot, revision) != expected:
        raise UnboundPage('Read inputs differ from write binding')
    return study.read_both(snapshot, revision['ridge'])


def capture_writer(write, columns):
    def wrapped(params, velocity, key, target, gate, mode, differentiable):
        if mode.tolist() == [1]:
            if gate.tolist() != [1.] or key.ndim != 2 or key.shape[0] != 1:
                raise ValueError('Expected one unit-gated event')
            columns.append(key[0].detach().clone())
        elif mode.tolist() != [0]:
            raise ValueError('Unexpected write mode')
        return write(params, velocity, key, target, gate, mode, differentiable)
    return wrapped


@contextmanager
def capture(model):
    columns = [[], []]
    with ExitStack() as stack:
        for site, history in zip(model.memories, columns, strict=True):
            stack.enter_context(patch.object(site, 'write_temporal', capture_writer(site.write_temporal, history)))
        yield columns


def revision(model, state, base, tail):
    state.internal.validate(model, state)
    if len(state.pages) != 1 or not isinstance(state.pages[0], list) or state.cursor not in PREFIXES:
        raise UnboundPage('Expected registered active prefix')
    return dict(base=base, journal_tail=tail, cursor=state.cursor, encoding=state.internal.encoding,
                keys=state.internal.event_keys[0][:state.cursor].tolist(), ridge=model.config.history_ridge)


def address_page(model, state, columns):
    return [(matrix[0], site.initial[1], torch.stack(history, dim=1))
            for site, (matrix, _), history in zip(model.memories, state.pages[0], columns, strict=True)]


def serial_page(model, state):
    columns = [[], []]
    for t, key in enumerate(state.internal.event_keys[0][:state.cursor]):
        keys = key.reshape(1)
        modes = torch.ones_like(keys)
        _, bound = model.representation(keys, modes, torch.tensor([t]))
        for site, history in zip(model.memories, columns, strict=True):
            history.append(model.memory_address(site, bound, keys, modes)[0])
    return address_page(model, state, columns)


def fresh(probe, model):
    state = probe.enable_event_key_index(model, probe.fresh_controlled_state(model))
    return probe.enable_independent_provenance(model, state)


def event_at(order, t):
    return dict(schema_version=journal.EVENT_SCHEMA_VERSION, key=order[t % len(order)],
                value=(t // 4 + 3 * (t % 4)) % 8, source='direct', quality=1., valid_at=t,
                cursor_before=t, cursor_after=t + 1, pages_before=1, pages_after=1,
                action='new' if t < 4 else 'correct')


def record(root, probe, model, name, order, *, make_event=event_at):
    base = probe.PINS[0]
    path = journal.ensure_journal(root / name, base)
    digest = journal.file_sha256(path)
    state = fresh(probe, model)
    receipts = {}
    with capture(model) as columns:
        for t in range(max(PREFIXES)):
            event = make_event(order, t)
            state, decision = probe.observe_sourced(model, state, event['key'], event['value'], 'direct', 1., t)
            if (decision['action'] != event['action'] or decision['history_time'] != t
                    or not decision['current_write'] or state.cursor != t + 1
                    or int(state.internal.event_keys[0][t]) != event['key']
                    or any(len(history) != t + 1 for history in columns)):
                raise ValueError('Unexpected recorded observation')
            row, digest = journal.append_event(path, expected_digest=digest, base_checkpoint_sha256=base, event=event)
            if state.cursor in PREFIXES:
                rev = revision(model, state, base, row['sha256'])
                receipts[str(state.cursor)] = binding(address_page(model, state, columns), rev)
    return dict(journal=digest, receipts=receipts)


def compare(page, original):
    return [dict(exact=projection_digest(trial[2]) == projection_digest(ref[2]),
                 max_abs=float((trial[2] - ref[2]).abs().max()))
            for trial, ref in zip(page, original, strict=True)]


def controls(page, rev, expected, previous, alternate):
    trials = {kind: (study.change(page, kind), rev, expected) for kind in study.VARIANTS if kind != 'clean'}
    trials.update(swap_seventeen=([page[0], study.change(page, 'swap')[1]], rev, expected),
                  version=(page, dict(rev, encoding=rev['encoding'] + 1), expected),
                  tail=(page, dict(rev, journal_tail='0' * 64), expected),
                  missing=(page, rev, None))
    if previous is not None:
        trials['rollback'] = (*previous, expected)
    for i, layer in enumerate(study.LAYERS):
        alt = alternate[i][0]
        if torch.equal(alt, page[i][0]) or not torch.equal(alternate[i][2], page[i][2]):
            raise ValueError('Expected different values at identical addresses')
        mixed = list(page)
        mixed[i] = alt, page[i][1], page[i][2]
        trials[f'other_matrix_{layer}'] = (mixed, rev, expected)
    for kind, args in trials.items():
        try:
            checked_read(*args)
        except UnboundPage:
            continue
        raise ValueError(f'Unbound read accepted: {kind}')
    return list(trials)


def alternate_pages(probe, model, events):
    # A second, equally long history differs only in its first value.
    state = fresh(probe, model)
    pages = {}
    for t, row in enumerate(events):
        event = row['event']
        value = 7 if t == 0 else event['value']
        state, decision = probe.observe_sourced(model, state, event['key'], value, 'direct', 1., t)
        if decision['action'] != event['action']:
            raise ValueError('Alternative history took a different action')
        if state.cursor in PREFIXES:
            pages[state.cursor] = serial_page(model, state)
    return pages


def replay(root, probe, model, name, order, manifest):
    base = probe.PINS[0]
    loaded = journal.load_journal(journal.journal_path(root / name), base)
    if loaded['digest'] != manifest['journal'] or loaded['event_count'] != max(PREFIXES):
        raise UnboundPage('Changed journal or incomplete history')
    if any(fingerprint(row['event']) != fingerprint(event_at(order, t))
           for t, row in enumerate(loaded['events'])):
        raise UnboundPage('Unexpected synthetic event')
    chat = SimpleNamespace(organism=model, state=fresh(probe, model))
    alternate = alternate_pages(probe, model, loaded['events'])
    previous = None
    results = {}
    with capture(model) as columns:
        for row in loaded['events']:
            probe.runtime.SporaChat.replay_structural_journal_event(chat, row['event'])
            state = chat.state
            if state.cursor not in PREFIXES:
                continue
            key = str(state.cursor)
            rev = revision(model, state, base, row['sha256'])
            observed = address_page(model, state, columns)
            expected = manifest['receipts'][key]
            if binding(observed, rev) != expected:
                raise UnboundPage('Replay differs from recorded writes')
            serial = serial_page(model, state)
            batch = study.inputs(model, state)
            report = dict(serial=compare(serial, observed), batch=compare(batch, observed))
            selected, _, fallback = checked_read(serial, rev, expected)
            report['fallback'] = fallback
            report['rejected'] = controls(serial, rev, expected, previous, alternate[state.cursor])
            # Targets are used only for scoring, never to authorize a read.
            labels = torch.tensor([r['event']['value'] for r in loaded['events'][:state.cursor]])
            targets = model.embedding(labels + model.config.value_start)
            report['errors'] = [study.max_error(read, site.target(targets).T.double())
                                for read, site in zip(selected, model.memories, strict=True)]
            results[key] = report
            previous = serial, rev
    return results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--verify', metavar='MANIFEST_SHA256')
    args = parser.parse_args()
    if torch.version.cuda is not None:
        raise RuntimeError('CPU-only torch required')
    torch.set_num_threads(1)
    from scripts import probe_spora_history_intervention as probe
    from scripts.deepseek_spora_delayed_fact_audit import load_individual_from_verified_checkpoint
    path = args.root / 'bindings.json'
    if args.verify is None:
        args.root.mkdir(exist_ok=False)
    else:
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != args.verify:
            raise UnboundPage('Manifest does not match separately supplied digest')
        manifest = json.loads(raw)
    if probe.loader.sha(probe.CHECKPOINT) != probe.PINS[0] or set(ORDERS['forward']).intersection(probe.KEYS):
        raise ValueError('Checkpoint or key assignment changed')
    model, _ = load_individual_from_verified_checkpoint(probe.CHECKPOINT)
    model.eval().requires_grad_(False)
    if args.verify is None:
        manifest = {name: record(args.root, probe, model, name, order) for name, order in ORDERS.items()}
        with path.open('xb') as stream:
            stream.write(json.dumps(manifest, sort_keys=True, allow_nan=False).encode())
        print(journal.file_sha256(path))
    else:
        result = {name: replay(args.root, probe, model, name, order, manifest[name])
                  for name, order in ORDERS.items()}
        print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()

"""Measure bound historical reads through the frozen native sites, without generation."""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import history_page_binding as bound
from scripts import history_reader_audit as pinned


ORDERS = {'forward': (12, 13, 14, 15), 'reverse': (15, 14, 13, 12), 'legacy': (0, 1)}
CHANGES = ('baseline', 'target', 'later', 'peer')


def event(order, t, *, change):
    row = bound.event_at(order, t)
    if len(order) == 2:
        row.update(value=(t // 2 + t % 2) % 8, action='new' if t < 2 else 'correct')
    changed = dict(baseline=None, target=0, later=len(order), peer=len(order) + 1)
    if t == changed[change]:
        row['value'] = (row['value'] + 4) % 8
    return row


def hidden_inputs(width):
    x = torch.randn(1, 1, width, generator=torch.Generator().manual_seed(181226))
    return {'zero16': torch.zeros_like(x).half(), 'fixed16': x.half(), 'fixed32': x.half().float()}


def load_reader(path):
    payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    state = pinned.reader_state(payload)
    cfg = pinned.CONFIG
    if tuple(cfg['layers']) != bound.study.LAYERS:
        raise ValueError('Reader layer assignment changed')
    reader = pinned.NativeSPORAMemoryReader(cfg['hidden_width'], cfg['memory_width'], cfg['strength'])
    reader.load_state_dict(state, strict=True)
    pinned.compare(reader.state_dict(), state)
    return reader.eval().requires_grad_(False)


def residuals(reader, hidden, index, matrix, address, replacement):
    args = (hidden, [matrix], index, address)
    raw = reader(*args)
    if replacement is None:
        replay = reader(*args)
        if not torch.equal(raw, replay):
            raise ValueError('Unstable original path on fallback')
        return raw.float() - hidden.float(), replay.float() - hidden.float()
    site = reader.native_sites[index]
    native = site.read_retrieved
    observed = []

    def substitute(x, query, recent):
        if observed or not torch.equal(query, torch.nn.functional.normalize(address, dim=-1)):
            raise ValueError('Unexpected query or repeated read')
        if replacement.shape != recent.shape or not torch.isfinite(replacement).all():
            raise ValueError('Invalid replacement')
        observed.append(native(x, query, recent))
        return native(x, query, replacement.to(recent))

    # Change only the retrieved vector. The original gate, experts and dtype casts still run.
    with patch.object(site, 'read_retrieved', substitute):
        corrected = reader(*args)
    if len(observed) != 1 or not torch.equal(reader(*args), raw):
        raise ValueError('Reader was not restored')
    control = hidden + reader.strength * (observed[0].to(hidden) - hidden)
    if not torch.equal(control, raw) or not torch.isfinite(corrected).all():
        raise ValueError('Unmodified reader control failed')
    return raw.float() - hidden.float(), corrected.float() - hidden.float()


def measure(reader, state, page, rev, receipt, hidden):
    # Keep all inputs local so no re-fetch from the live page can bypass validation.
    snapshot = [tuple(x.detach().clone() for x in site) for site in page]
    selected, diagnostics, fallback = bound.checked_read(snapshot, rev, receipt)
    results = read_column(reader, state, snapshot, selected, fallback, hidden, 0)
    spectrum = [d.get('rejected') for d in diagnostics]
    return dict(key=rev['keys'][0], fallback=fallback, rejected_spectra=spectrum, residuals=results)


def read_column(reader, state, snapshot, selected, fallback, hidden, column):
    results = {}
    for i, (matrix, _, addresses) in enumerate(snapshot):
        address = addresses[:, column].reshape(1, -1).contiguous()
        current_args = ([state.current[i]], i, state.current_addresses[i])
        for kind, x in hidden.items():
            before = reader(x, *current_args)
            replacement = None if fallback else selected[i][:, column].reshape(1, -1)
            pair = residuals(reader, x, i, matrix.unsqueeze(0), address, replacement)
            if not torch.equal(before, reader(x, *current_args)):
                raise ValueError('Current path changed')
            results[kind, i] = pair
    return results


def replay(root, probe, model, reader, name, order, change, manifest, hidden):
    base = probe.PINS[0]
    loaded = bound.journal.load_journal(bound.journal.journal_path(root / name), base)
    if loaded['digest'] != manifest['journal'] or loaded['event_count'] != max(bound.PREFIXES):
        raise bound.UnboundPage('Unexpected journal')
    chat = SimpleNamespace(organism=model, state=bound.fresh(probe, model))
    result = {}
    for t, row in enumerate(loaded['events']):
        if bound.fingerprint(row['event']) != bound.fingerprint(event(order, t, change=change)):
            raise bound.UnboundPage('Wrong condition')
        probe.runtime.SporaChat.replay_structural_journal_event(chat, row['event'])
        state = chat.state
        if state.cursor not in bound.PREFIXES:
            continue
        rev = bound.revision(model, state, base, row['sha256'])
        page = bound.serial_page(model, state)
        key = order[0]
        if rev['keys'][0] != key:
            raise bound.UnboundPage('Wrong first entity')
        current = SimpleNamespace(current=state.current,
                                  current_addresses=[s.current_basis[key:key+1] for s in model.memories])
        expected = manifest['receipts'][str(state.cursor)]
        for trial, pin in [(page, None), (bound.study.change(page, 'swap_five'), expected)]:
            try:
                measure(reader, current, trial, rev, pin, hidden)
            except bound.UnboundPage:
                continue
            raise ValueError('Unbound trial reached the reader')
        result[state.cursor] = measure(reader, current, page, rev, expected, hidden)
    return result


def contrast(left, right):
    if left['key'] != right['key'] or left['fallback'] != right['fallback']:
        raise ValueError('Mismatched entity or numerical decision')
    changes = {}
    for (kind, i), pair in left['residuals'].items():
        delta = [b.double() - a.double() for a, b in zip(pair, right['residuals'][kind, i], strict=True)]
        raw, fixed = [float(x.norm()) for x in delta]
        cosine = float((delta[0] * delta[1]).sum()) / (raw * fixed) if raw and fixed else None
        changes.setdefault(kind, {})[bound.study.LAYERS[i]] = [raw, fixed, cosine]
    return changes


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--verify', metavar='WRITE_MANIFEST_SHA256')
    args = parser.parse_args()
    if torch.version.cuda is not None:
        raise RuntimeError('CPU-only torch required')
    torch.set_num_threads(1)
    from scripts import probe_spora_history_intervention as probe
    from scripts.deepseek_spora_delayed_fact_audit import load_individual_from_verified_checkpoint
    path = args.root / 'bindings.json'
    pinned.checked(probe.CHECKPOINT, probe.PINS[0])
    if args.verify is None:
        args.root.mkdir(exist_ok=False)
    else:
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != args.verify:
            raise bound.UnboundPage('Manifest changed')
        manifest = json.loads(raw)
        reader = load_reader(probe.CHECKPOINT)
        hidden = hidden_inputs(reader.hidden_width)
    model, _ = load_individual_from_verified_checkpoint(probe.CHECKPOINT)
    model.eval().requires_grad_(False)
    if model.config.current_address != 'orthogonal' or set(probe.KEYS).intersection(ORDERS['forward']):
        raise ValueError('Unexpected address configuration')
    results = {}
    for direction, order in ORDERS.items():
        runs = {}
        for change in CHANGES:
            name = f'{direction}-{change}'
            if args.verify is None:
                results[name] = bound.record(args.root, probe, model, name, order,
                                             make_event=partial(event, change=change))
            else:
                runs[change] = replay(args.root, probe, model, reader, name, order, change, manifest[name], hidden)
        if args.verify is not None:
            for n in bound.PREFIXES:
                ref = runs['baseline'][n]
                if any(run[n]['rejected_spectra'] != ref['rejected_spectra'] for run in runs.values()):
                    raise ValueError('Address spectrum changed across matched inputs')
                results[f'{direction}-{n}'] = dict(fallback=ref['fallback'], rejected=ref['rejected_spectra'], changes={
                    change: contrast(ref, runs[change][n]) for change in CHANGES[1:]})
    if args.verify is None:
        with path.open('xb') as stream:
            stream.write(json.dumps(results, sort_keys=True, allow_nan=False).encode())
        print(bound.journal.file_sha256(path))
    else:
        print(json.dumps(results, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()

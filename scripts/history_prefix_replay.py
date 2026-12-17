"""Replay independently bound prefixes and recover a full synthetic RLS page in two parts."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from scripts import history_page_binding as bound
from scripts import history_reader_residual as previous
from scripts.spora_event_scan_selector import select_event


MANIFEST = '4bfe057c213389dd56be0da85745b896b71c902699ab7b6d6dfed82587104f8b'
SPLIT, END = 32, 64


def suffix(matrix, prefix, a, b, ridge):
    # Subtract the prefix normal equations: (V - M B) B^T = (M - P)(ridge I + A A^T).
    m, p, a, b = (x.double() for x in (matrix, prefix, a, b))
    delta = m - p
    # Express the Gram solve in the existing guarded solver's initial-matrix form.
    prior = p - ((delta @ a) @ a.T) / ridge
    _, gram, condition = bound.study.recover(m, prior, b, ridge)
    q, r = torch.linalg.qr(b, mode='reduced')
    rhs = delta @ (ridge * q + a @ (a.T @ q))
    qr = m @ b + torch.linalg.solve_triangular(r, rhs.T, upper=True).T
    if not torch.isfinite(qr).all():
        raise ValueError('Nonfinite suffix reconstruction')
    return dict(gram=gram, qr=qr, condition=condition)


def split_read(snapshots, receipts, tails):
    pages = {}
    for n in (SPLIT, END):
        if n not in snapshots or not receipts.get(str(n)) or not tails.get(n):
            raise bound.UnboundPage('Missing checkpoint')
        page, rev = snapshots[n]
        page = [tuple(x.detach().clone() for x in site) for site in page]
        rev = deepcopy(rev)
        if (rev['cursor'] != n or rev['journal_tail'] != tails[n]
                or bound.binding(page, rev) != receipts[str(n)]):
            raise bound.UnboundPage('Wrong checkpoint')
        pages[n] = page, rev
    first, start = pages[SPLIT]
    full, end = pages[END]
    if (any(start[k] != end[k] for k in ('base', 'encoding', 'ridge'))
            or start['keys'] != end['keys'][:SPLIT]):
        raise bound.UnboundPage('Incompatible revisions')
    for (_, initial, a), (_, prior, k) in zip(first, full, strict=True):
        if not torch.equal(initial, prior) or not torch.equal(a, k[:, :SPLIT]):
            raise bound.UnboundPage('Incompatible address sequence or prior')
    _, heads, fallback = bound.study.read_both(first, start['ridge'])
    ends = []
    for (p, _, a), (m, _, k) in zip(first, full, strict=True):
        try:
            ends.append(suffix(m, p, a, k[:, SPLIT:], end['ridge']))
        except bound.study.UnstableAddresses as exc:
            ends.append(dict(rejected=exc.extremes))
            fallback = True
    gaps = [bound.study.max_error(d['gram'], d['qr']) for d in heads + ends if 'gram' in d]
    if not fallback and max(gaps) >= 1e-9:
        fallback = True
    if fallback:
        reads = [m.double() @ k.double() for m, _, k in full]
    else:
        reads = [torch.cat((a['gram'], b['gram']), dim=1) for a, b in zip(heads, ends, strict=True)]
    qr = None if fallback else [torch.cat((a['qr'], b['qr']), dim=1) for a, b in zip(heads, ends, strict=True)]
    return reads, qr, dict(fallback=fallback, gap=max(gaps, default=None),
                       conditions=[d.get('condition') for d in heads + ends])


def full_first(snapshots, receipts, tails, *, restore_midpoint=None):
    """Restore a bound midpoint only on numerical rejection of the full page."""
    if END not in snapshots:
        raise bound.UnboundPage('Missing full page')
    page, rev = snapshots[END]
    if rev['cursor'] != END or not tails.get(END) or rev['journal_tail'] != tails[END]:
        raise bound.UnboundPage('Unexpected full-page version')
    original, _, fallback = bound.checked_read(page, rev, receipts.get(str(END)))
    if not fallback:
        return original, 'full'
    if SPLIT not in snapshots and restore_midpoint is not None:
        if not receipts.get(str(SPLIT)) or not tails.get(SPLIT):
            raise bound.UnboundPage('Missing midpoint binding')
        restored = restore_midpoint()
        if not isinstance(restored, tuple) or len(restored) != 2:
            raise bound.UnboundPage('Invalid midpoint restore')
        snapshots = dict(snapshots)
        snapshots[SPLIT] = restored
    result, _, details = split_read(snapshots, receipts, tails)
    return result, 'raw' if details['fallback'] else 'split'


def holdout_cases(probe, model):
    keys = [k for k in range(16, model.config.key_count) if k not in probe.KEYS]
    if len(keys) < 16:
        raise ValueError('Not enough unused keys')
    for i in range(4):
        group = keys[4*i:4*i+4]
        yield f'group-{i}-forward', group, None
        yield f'group-{i}-reverse', group[::-1], None


def holdout_event(order, t):
    return dict(bound.event_at(order, t), value=(5*t + 3*(t//4) + 2) % 8)


def archive(root, name, order, change, base, entry, *, event_fn=previous.event):
    path = bound.journal.journal_path(root / name)
    data = bound.journal.load_journal(path, base)
    rows = data['events']
    if data['digest'] != entry['journal'] or len(rows) != END:
        raise bound.UnboundPage('Journal differs from recorded experiment')
    for t, row in enumerate(rows):
        event = holdout_event(order, t) if change is None else event_fn(order, t, change=change)
        if bound.fingerprint(row['event']) != bound.fingerprint(event):
            raise bound.UnboundPage('Unexpected recorded event')
    return rows, path.stat().st_size


def restore(probe, model, rows, n):
    chat = SimpleNamespace(organism=model, state=bound.fresh(probe, model))
    for row in rows[:n]:
        probe.runtime.SporaChat.replay_structural_journal_event(chat, row['event'])
    rev = bound.revision(model, chat.state, probe.PINS[0], rows[n - 1]['sha256'])
    if rev['cursor'] != n:
        raise bound.UnboundPage('Cursor changed')
    return chat.state, (bound.serial_page(model, chat.state), rev)


def visibility(model, states, rows, order):
    counts = {}
    for key in order:
        for n in (8, SPLIT):
            for kind, size, cutoff, as_of in [('prefix', n, n - 1, END - 1),
                                               ('bounded', END, n - 1, END - 1),
                                               ('effective', END, None, n - 1),
                                               ('latest', END, None, END - 1)]:
                if kind == 'latest' and n != SPLIT:
                    continue
                # The sealed experiment contains only direct observations, valid at arrival.
                limit = min(size - 1, as_of, END - 1 if cutoff is None else cutoff)
                expected = max(t for t in range(limit + 1) if rows[t]['event']['key'] == key)
                answer = select_event(model, states[size], key, 'effective_latest', as_of=as_of, known_by=cutoff)
                status = answer['status']
                if status == 'experimental_candidate':
                    status = 'correct' if answer['event_time'] == expected else 'wrong'
                elif status == 'abstain':
                    status = 'abstain:' + answer['reason']
                counts.setdefault(f'{kind}-{n}' if kind != 'latest' else kind, Counter())[status] += 1
    return counts


def errors(reads, target):
    groups = {'first': slice(1), 'early': slice(8)}
    if reads[0].size(1) >= SPLIT:
        groups['head'] = slice(SPLIT)
    if reads[0].size(1) == END:
        groups['tail'] = slice(SPLIT, END)
    return {label: [bound.study.max_error(read[:, part], y[:, part])
                    for read, y in zip(reads, target, strict=True)] for label, part in groups.items()}


def measure(probe, model, rows, order, receipts, *, compare_policy=False):
    states, snapshots, timing, modes, fallback = {}, {}, {}, {}, {}
    tails = {n: rows[n - 1]['sha256'] for n in bound.PREFIXES}
    for n in bound.PREFIXES:
        start = perf_counter()
        states[n], snapshots[n] = restore(probe, model, rows, n)
        timing[f'replay-{n}'] = perf_counter() - start
        page, rev = snapshots[n]
        start = perf_counter()
        corrected, _, fallback[n] = bound.checked_read(page, rev, receipts.get(str(n)))
        timing[f'solve-{n}'] = perf_counter() - start
        modes[f'raw-{n}'] = [m.double() @ k.double() for m, _, k in page]
        modes[f'checked-{n}'] = corrected
    start = perf_counter()
    modes['split'], qr, details = split_read(snapshots, receipts, tails)
    timing['split'] = perf_counter() - start
    if qr is not None:
        modes['split-qr'] = qr
    if compare_policy:
        start = perf_counter()
        modes['policy'], route = full_first(snapshots, receipts, tails)
        timing['policy'] = perf_counter() - start
        expected = modes[{'full': 'checked-64', 'split': 'split', 'raw': 'raw-64'}[route]]
        if not all(torch.equal(a, b) for a, b in zip(modes['policy'], expected, strict=True)):
            raise ValueError('Policy changed selected outputs')
        details['policy'] = route
    if details['fallback'] and not all(torch.equal(a, b) for a, b in zip(modes['split'], modes['raw-64'], strict=True)):
        raise ValueError('Partial fallback')
    first, rev = snapshots[SPLIT]
    full, _ = snapshots[END]
    impostor = [(m, prior, k[:, :SPLIT]) for m, prior, k in full]
    for trial, pins in [(snapshots, {'64': receipts['64']}),
                        ({**snapshots, SPLIT: (impostor, rev)}, receipts),
                        ({**snapshots, SPLIT: snapshots[END]}, receipts)]:
        try:
            split_read(trial, pins, tails)
        except bound.UnboundPage:
            continue
        raise ValueError('Invalid prefix was accepted')
    # No ground-truth vectors are constructed before all read paths finish.
    values = torch.tensor([row['event']['value'] for row in rows]) + model.config.value_start
    target = [site.target(model.embedding(values)).T.double() for site in model.memories]
    return dict(errors={k: errors(v, target) for k, v in modes.items()}, fallback=fallback, split=details,
                matrix_bytes=sum(m.numel() * m.element_size() for m, _, _ in first),
                visibility=visibility(model, states, rows, order)), timing


@torch.no_grad()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--compare-policy', action='store_true')
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--record-holdout', action='store_true')
    options.add_argument('--verify-holdout', metavar='MANIFEST_SHA256')
    args = parser.parse_args()
    if args.record_holdout and args.compare_policy:
        parser.error('Policy comparison requires recorded data')
    if torch.version.cuda is not None:
        raise RuntimeError('CPU-only torch required')
    torch.set_num_threads(1)
    from scripts import probe_spora_history_intervention as probe
    from scripts.deepseek_spora_delayed_fact_audit import load_individual_from_verified_checkpoint
    path = args.root / 'bindings.json'
    if not args.record_holdout:
        raw = path.read_bytes()
        expected = MANIFEST if args.verify_holdout is None else args.verify_holdout
        if sha256(raw).hexdigest() != expected:
            raise bound.UnboundPage('Write manifest mismatch')
        manifest = json.loads(raw)
    previous.pinned.checked(probe.CHECKPOINT, probe.PINS[0])
    model, _ = load_individual_from_verified_checkpoint(probe.CHECKPOINT)
    model.eval().requires_grad_(False)
    if args.record_holdout:
        args.root.mkdir(exist_ok=False)
        manifest = {name: bound.record(args.root, probe, model, name, order, make_event=holdout_event)
                    for name, order, _ in holdout_cases(probe, model)}
        with path.open('xb') as stream:
            stream.write(json.dumps(manifest, sort_keys=True, allow_nan=False).encode())
        print(bound.journal.file_sha256(path))
        return
    cases = [(f'{direction}-{change}', order, change) for direction, order in previous.ORDERS.items()
             for change in previous.CHANGES] if args.verify_holdout is None else list(holdout_cases(probe, model))
    if set(manifest) != {name for name, _, _ in cases}:
        raise bound.UnboundPage('Unexpected case set')
    reports, timings = {}, {}
    for name, order, change in cases:
        entry = manifest[name]
        rows, size = archive(args.root, name, order, change, probe.PINS[0], entry)
        reports[name], timings[name] = measure(probe, model, rows, order, entry['receipts'],
                                               compare_policy=args.compare_policy)
        reports[name]['journal_bytes'] = size
    print(json.dumps(dict(reports=reports, seconds=timings, manifest_bytes=len(raw)), sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()

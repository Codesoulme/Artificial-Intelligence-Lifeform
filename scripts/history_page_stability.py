"""CPU-only paired reconstruction checks on fresh synthetic history pages."""
import json
from dataclasses import replace

import torch

from scripts.history_page_read_audit import UnstableAddresses, recover
from spora.internal_memory import _decode_provenance, read_provenance_batch


LAYERS = (5, 17)
VARIANTS = ('clean', 'fp16', 'drift', 'swap', 'swap_five')


def sequences(probe, config):
    available = [k for k in range(config.key_count) if k not in probe.KEYS]
    if len(available) < 6 or min(config.time_count, config.memory_width) < 64:
        raise ValueError('Insufficient capacity for registered cases')
    old, fresh = available[:2], available[2:6]
    for order, keys in [('forward', fresh), ('reverse', fresh[::-1])]:
        events = [(keys[t % 4], (t // 4 + 3 * (t % 4)) % 8) for t in range(64)]
        for n in (8, 32, 64):
            yield f'{order}-{n}', events[:n]
    yield 'legacy-64', [(old[t % 2], (t // 2 + t % 2) % 8) for t in range(64)]


def write_page(probe, model, events):
    state = probe.enable_event_key_index(model, probe.fresh_controlled_state(model))
    state = probe.enable_independent_provenance(model, state)
    seen = set()
    actions = []
    for t, (key, value) in enumerate(events):
        state, decision = probe.observe_sourced(model, state, key, value, 'direct', 1., t)
        action = 'correct' if key in seen else 'new'
        if (decision['history_time'] != t or decision['source'] != 'direct'
                or not decision['current_write'] or decision['action'] != action
                or state.cursor != t + 1 or int(state.internal.event_keys[0][t]) != key):
            raise ValueError(f'Unexpected decision or event index at {t}: {decision}')
        seen.add(key)
        actions.append(action)
    state.internal.validate(model, state)
    if (len(state.pages) != 1 or not isinstance(state.pages[0], list)
            or state.internal.encoding != 2 or model.config.history_writer != 'rls'
            or model.config.temporal_kind != 'split'
            or state.internal.event_keys[0][:state.cursor].tolist() != [k for k, _ in events]):
        raise ValueError('Unexpected active history')
    return state, actions


def inputs(model, state):
    keys = state.internal.event_keys[0][:state.cursor]
    modes = torch.ones_like(keys)
    _, bound = model.representation(keys, modes, torch.arange(state.cursor))
    return [(matrix[0], site.initial[1], model.memory_address(site, bound, keys, modes).T)
            for site, (matrix, _) in zip(model.memories, state.pages[0], strict=True)]


def change(page, variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown perturbation')
    result = []
    for layer, (matrix, prior, keys) in zip(LAYERS, page, strict=True):
        if variant == 'fp16':
            matrix = matrix.half().to(matrix.dtype)
        elif variant == 'drift':
            keys = keys.clone()
            keys[:, 0] = torch.nn.functional.normalize(keys[:, 0] + .001 * keys[:, 1], dim=0)
        elif variant == 'swap' or (variant == 'swap_five' and layer == 5):
            keys = keys.clone()
            keys[:, :2] = keys[:, [1, 0]]
        result.append((matrix, prior, keys))
    return result


def qr_read(matrix, prior, keys, ridge):
    # Solve R X^T = ((M - M0) Q)^T, without forming the Gram matrix.
    m, m0, k = (x.double() for x in (matrix, prior, keys))
    q, r = torch.linalg.qr(k, mode='reduced')
    correction = torch.linalg.solve_triangular(r, ((m - m0) @ q).T, upper=True).T
    result = m @ k + ridge * correction
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite QR reconstruction')
    return result


def read_both(page, ridge):
    if len(page) != 2:
        raise ValueError('Expected two read sites')
    raw = [m.double() @ k.double() for m, _, k in page]
    diagnostics = []
    for site in page:
        try:
            _, gram, condition = recover(*site, ridge)
        except UnstableAddresses as error:
            diagnostics.append(dict(rejected=error.extremes))
            continue
        diagnostics.append(dict(condition=condition, gram=gram, qr=qr_read(*site, ridge)))
    # A healthy peer is useful for diagnosis but never returned as a partial correction.
    fallback = any('rejected' in item for item in diagnostics)
    selected = raw if fallback else [item['gram'] for item in diagnostics]
    return selected, diagnostics, fallback


def max_error(left, right):
    return float((left - right).norm(dim=0).max())


def source_errors(rows, actions):
    return [t for t, (row, action) in enumerate(zip(rows, actions, strict=True))
            if any(row.get(field) != expected for field, expected in
                   [('action', action), ('source', 'direct'), ('quality', 1.), ('valid_at', t)])]


@torch.no_grad()
def measure(probe, model, events, variants):
    state, actions = write_page(probe, model, events)
    page = inputs(model, state)
    snapshots = [[x.clone() for x in site] for site in page]
    pairs = [(key, t) for t, (key, _) in enumerate(events)]
    original = read_provenance_batch(model, state, pairs)
    report = dict(source_errors=source_errors(original, actions), variants={})
    for variant in variants:
        trial = change(page, variant)
        selected, details, fallback = read_both(trial, model.config.history_ridge)
        # Test the actual source reader against matrix rounding. Reconstructed address
        # perturbations live downstream of the state, so also probe those columns directly.
        trial_state = state
        if variant == 'fp16':
            bank = [[m.unsqueeze(0), old[1]] for (m, _, _), old in zip(trial, state.pages[0], strict=True)]
            trial_state = replace(state, pages=[bank])
        trial_state.internal.validate(model, trial_state)
        observed = read_provenance_batch(model, trial_state, pairs)
        internal = state.internal
        projected = internal.provenance[0] @ trial[-1][2]
        decoded = [_decode_provenance(column, t, internal.encoding) for t, column in enumerate(projected.T)]
        summary = dict(fallback=fallback, source_changed=observed != original,
                       projected_errors=source_errors(decoded, actions), layers={})
        report['variants'][variant] = summary
        # Only the scorer sees the target values after both read algorithms have finished.
        labels = torch.tensor([value for _, value in events]) + model.config.value_start
        for layer, site, (m, _, k), result, diag in zip(
                LAYERS, model.memories, trial, selected, details, strict=True):
            target = site.target(model.embedding(labels)).T.double()
            raw = m.double() @ k.double()
            row = dict(raw=max_error(raw, target), selected=max_error(result, target),
                       equals_raw=torch.equal(result, raw))
            if 'rejected' in diag:
                row['rejected'] = diag['rejected']
            else:
                row.update(condition=diag['condition'], gram=max_error(diag['gram'], target),
                           qr=max_error(diag['qr'], target), gap=max_error(diag['gram'], diag['qr']))
                row['within_tolerance'] = max(row['gram'], row['qr']) < 1e-4 and row['gap'] < 1e-9
            if fallback and not row['equals_raw']:
                raise ValueError('Partial correction on rejected page')
            summary['layers'][layer] = row
    if not all(torch.equal(x, y) for a, b in zip(page, snapshots, strict=True)
               for x, y in zip(a, b, strict=True)):
        raise ValueError('Original input changed')
    return report


def main():
    if torch.version.cuda is not None:
        raise RuntimeError('CPU-only torch required')
    torch.set_num_threads(1)
    from scripts import probe_spora_history_intervention as probe
    from scripts.deepseek_spora_delayed_fact_audit import load_individual_from_verified_checkpoint
    if probe.loader.sha(probe.CHECKPOINT) != probe.PINS[0]:
        raise ValueError('Checkpoint changed')
    model, _ = load_individual_from_verified_checkpoint(probe.CHECKPOINT)
    model.eval().requires_grad_(False)
    results = {name: measure(probe, model, events, ('clean',) if name == 'legacy-64' else VARIANTS)
               for name, events in sequences(probe, model.config)}
    print(json.dumps(dict(checkpoint=probe.PINS[0], ridge=model.config.history_ridge, pages=results),
                     allow_nan=False, sort_keys=True))


if __name__ == '__main__':
    main()

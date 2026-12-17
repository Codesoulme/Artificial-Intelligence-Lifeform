"""Read-only de-regularization experiment on fresh, active RLS pages."""
import json
import math

import torch


class UnstableAddresses(ValueError):
    def __init__(self, spectrum):
        super().__init__('Unstable event addresses')
        self.extremes = [float(spectrum[0]), float(spectrum[-1])]


def recover(matrix, prior, keys, ridge):
    """Return original and corrected event reads, without access to written values."""
    if (not math.isfinite(ridge) or ridge <= 0 or matrix.ndim != 2 or prior.shape != matrix.shape
            or keys.ndim != 2 or keys.shape[0] != matrix.shape[1]
            or not 0 < keys.shape[1] <= keys.shape[0]
            or not all(torch.isfinite(t).all() for t in (matrix, prior, keys))):
        raise ValueError('Invalid history page')
    matrix, prior, keys = (t.double() for t in (matrix, prior, keys))
    gram = keys.T @ keys
    spectrum = torch.linalg.eigvalsh(gram)
    if spectrum[0] <= 1e-6 or spectrum[-1] > 1e4 * spectrum[0]:
        raise UnstableAddresses(spectrum)
    # With unit write gates, M-M0 = (V-M0 K) (G + ridge I)^-1 K^T.
    reads = matrix @ keys
    corrected = reads + ridge * torch.linalg.solve(gram, ((matrix - prior) @ keys).T).T
    if not torch.isfinite(corrected).all():
        raise ValueError('Nonfinite reconstruction')
    return reads, corrected, float(spectrum[-1] / spectrum[0])


def read_page(model, state, *, report_unstable=False):
    if (model.config.history_writer != 'rls' or model.config.temporal_kind != 'split'
            or len(state.pages) != 1 or not isinstance(state.pages[0], list)
            or not 0 < state.cursor <= model.config.time_count or state.internal.event_keys is None):
        raise ValueError('Expected one indexed active page')
    keys = state.internal.event_keys[0][:state.cursor]
    modes = torch.ones_like(keys)
    times = torch.arange(state.cursor, device=keys.device)
    _, bound = model.representation(keys, modes, times)
    for site, (matrix, _) in zip(model.memories, state.pages[0], strict=True):
        addresses = model.memory_address(site, bound, keys, modes).T
        try:
            yield recover(matrix[0], site.initial[1], addresses, model.config.history_ridge)
        except UnstableAddresses as exc:
            if not report_unstable:
                raise
            yield dict(status='rejected', eigenvalue_range=exc.extremes)


def measure(probe, model, events, *, report_unstable=False):
    state = probe.enable_event_key_index(model, probe.fresh_controlled_state(model))
    state = probe.enable_independent_provenance(model, state)
    for t, (key, value) in enumerate(events):
        state, decision = probe.observe_sourced(model, state, key, value, 'direct', 1., t)
        if decision['history_time'] != t or not decision['current_write']:
            raise ValueError('Unexpected write decision')
    results = list(read_page(model, state, report_unstable=report_unstable))
    # Only the evaluator sees event values; neither read uses them as inputs.
    labels = torch.tensor([value for _, value in events]) + model.config.value_start
    for site, result in zip(model.memories, results, strict=True):
        if isinstance(result, dict):
            yield result
            continue
        raw, fixed, condition = result
        target = site.target(model.embedding(labels)).T.double()
        yield raw, fixed, condition, target


@torch.no_grad()
def audit(probe, model):
    cases = [c for c in probe.crossed_cases() if c['mode'] == 'past']
    report = {}
    for a, b in zip(cases[::2], cases[1::2], strict=True):
        if a['question'] != b['question'] or a['varied'] != b['varied']:
            raise ValueError('Unexpected pair')
        changed = 0 if a['varied'] == 'past' else 2
        left, right = (list(measure(probe, model, case['events'])) for case in (a, b))
        for layer, x, y in zip((5, 17), left, right, strict=True):
            group = report.setdefault(layer, dict(condition=[], raw_error=[], corrected_error=[],
                                                   relevant=[], unrelated=[]))
            for raw, fixed, condition, target in (x, y):
                group['condition'].append(condition)
                group['raw_error'].extend((raw - target).norm(dim=0).tolist())
                group['corrected_error'].extend((fixed - target).norm(dim=0).tolist())
            same_target = torch.equal(x[3][:, 0], y[3][:, 0])
            if same_target != (changed != 0):
                raise ValueError('Unexpected first-event target')
            name = 'relevant' if changed == 0 else 'unrelated'
            group[name].append([float((x[k][:, 0] - y[k][:, 0]).norm()) for k in (0, 1, 3)])
    return report


@torch.no_grad()
def stress(probe, model):
    # Disjoint from the two development subjects and the holdout subjects.
    keys = [k for k in range(model.config.key_count) if k not in probe.KEYS]
    if len(keys) < 2:
        raise ValueError('Insufficient unused entity keys')
    n = min(model.config.time_count, model.config.memory_width)
    events = [(keys[t % 2], (t // 2 + t % 2) % 8) for t in range(n)]
    result = {}
    for count in sorted({min(s, n) for s in (8, 32, n)}):
        result[count] = {}
        samples = measure(probe, model, events[:count], report_unstable=True)
        for layer, sample in zip((5, 17), samples, strict=True):
            if isinstance(sample, dict):
                result[count][layer] = sample
                continue
            raw, fixed, condition, target = sample
            result[count][layer] = dict(condition=condition,
                                        raw_max=float((raw - target).norm(dim=0).max()),
                                        corrected_max=float((fixed - target).norm(dim=0).max()))
    return result


def main():
    if torch.version.cuda is not None:
        raise RuntimeError('CPU-only torch required')
    torch.set_num_threads(1)
    from scripts import probe_spora_history_intervention as probe
    from scripts.deepseek_spora_delayed_fact_audit import load_individual_from_verified_checkpoint
    if probe.loader.sha(probe.CHECKPOINT) != probe.PINS[0]:
        raise ValueError('Checkpoint changed')
    model, _ = load_individual_from_verified_checkpoint(probe.CHECKPOINT)
    result = audit(probe, model.eval().requires_grad_(False))
    print(json.dumps(dict(ridge=model.config.history_ridge, layers=result, stress=stress(probe, model)),
                     allow_nan=False))


if __name__ == '__main__':
    main()

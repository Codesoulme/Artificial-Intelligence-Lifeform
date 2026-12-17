"""Frozen development-set reader interventions. Import torch only after preflight."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

from scripts import history_preflight
from scripts.history_boundary_replay import boundary_stats, check_step

MASKS = {'off': (), 'both': (0, 1), 'five': (0,), 'seventeen': (1,)}
ARCHIVES = (
    '040ca79aa260d8aca11edc8d014b1fccbdfd40325bee76c959c01c476854378d',
    '0deca16bcfde9dfd84957b9595827bd1c1f97d5b5144a4c1c4c818c1173ee6c0',
    '7d8024c59a4432c707f8d7f3106e1b6133889859d13d2750841eaff574e2b1cb',
    '3a201a123e49adb22739370a87722fa9b0549778bbe683a34445e37b36381578',
)


def references(score, tok):
    data = [(score.probe.ROOT / f'history-{name}-20261217-{order}.json').read_bytes()
            for name in ('intervention', 'crossed') for order in ('a', 'b')]
    if tuple(sha256(d).hexdigest() for d in data) != ARCHIVES:
        raise ValueError('Development archive mismatch')
    a, b, c, d = map(json.loads, data)
    original = score.verify_pair(a, b, tok)
    off = {r['question']: r for r in original if r['arm'] == 'off'}
    return off, score.verify_pair(c, d, tok, crossed=True)


@contextmanager
def intervene(decoder, mask):
    if tuple(decoder.layer_indices) != (5, 17):
        raise ValueError('Unexpected reader layers')
    enabled = MASKS[mask]
    forward = decoder.reader.forward

    def selected(hidden, matrices, site, address):
        if site not in (0, 1):
            raise ValueError('Unexpected reader site')
        return forward(hidden, matrices, site, address) if site in enabled else hidden

    with patch.object(decoder.reader, 'forward', selected):
        yield


def check_trace(mask, trace, ref, off):
    if trace['prompt'] != ref['prompt'] or trace['prediction'] != ref['expected']:
        raise ValueError('Prompt or prediction changed')
    for i, (site, saved) in enumerate(zip(trace['sites'], ref['sites'], strict=True)):
        if any(site[k] != saved[k] for k in ('address', 'bank', 'read')):
            raise ValueError('Reader inputs changed')
        norm = site['norm']
        if not math.isfinite(norm) or not (norm > 0 if i in MASKS[mask] else norm == 0):
            raise ValueError('Unexpected residual')
        if i == 0 and i in MASKS[mask] and site['residual'] != saved['residual']:
            raise ValueError('Upstream residual changed')
    if mask == 'both':
        check_step(ref, trace['prediction'], trace)
    elif mask == 'off':
        check_step(off, None, dict(trace, sites=[]))


def measure(probe, chat, mask, ref, off, boundary, limit):
    args, expected, prediction = probe.prepare(chat, ref)
    with intervene(chat.decoder, mask):
        trace, (p, _) = probe.capture(chat, ref['question'], args, expected, limit=limit)
    first = trace['tokens'][0]
    trace.update(prediction=prediction, boundary=dict(
        **boundary_stats(p, boundary, first), greedy=first, tied_top=int((p == p[first]).sum())))
    check_trace(mask, trace, ref, off)
    return trace, p


def signature(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_atomic(path, data, *, replace):
    tmp = NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8')
    staged = Path(tmp.name)
    try:
        with tmp:
            json.dump(data, tmp, allow_nan=False, ensure_ascii=replace,
                      indent=None if replace else 2)
            tmp.flush()
            os.fsync(tmp.fileno())
        if replace:
            staged.replace(path)
        else:
            # Publish only a complete archive, without replacing a concurrent result.
            os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def save_progress(path, state):
    write_atomic(path, dict(state=state, digest=signature(state)), replace=True)


def publish_result(output, progress, result):
    write_atomic(output, result, replace=False)
    progress.unlink()


def restore(path, protocol, plan):
    saved = json.loads(path.read_bytes())
    state = saved['state']
    pairs = state['pairs']
    if (signature(state) != saved['digest'] or state['protocol'] != protocol
            or [(p['mask'], p['start']) for p in pairs] != plan[:len(pairs)]
            or any(len(p['rows']) != 2 for p in pairs)):
        raise ValueError('Invalid or incompatible progress')
    return state


def run(score, chat, off, refs, boundary, reverse, steps=None, *, progress, resume):
    probe = score.probe
    masks = ('five', 'seventeen') if steps is not None else tuple(MASKS)
    limit = probe.LIMIT if steps is not None else 1
    order = -1 if reverse else 1
    rows = {mask: [None] * len(refs) for mask in masks}
    plan = [(mask, j) for mask in masks[::order] for j in range(0, len(refs), 2)[::order]]
    protocol = signature([ARCHIVES, reverse, limit, steps, boundary, probe.loader.WEIGHT_SHA,
                          probe.PINS, probe.CAP, probe.torch.__version__,
                          [sha256(Path(m.__file__).read_bytes()).hexdigest()
                           for m in (probe, score, probe.runtime, history_preflight)],
                          sha256(Path(__file__).read_bytes()).hexdigest()])
    state = (restore(progress, protocol, plan) if resume else
             dict(protocol=protocol, pairs=[], peak=0, reserved=0))
    for n, (mask, j) in enumerate(plan):
        if n < len(state['pairs']):
            rows[mask][j:j+2] = state['pairs'][n]['rows']
            continue
        for i in (j, j+1)[::order]:
            ref = refs[i]
            trace, p = measure(probe, chat, mask, ref, off[ref['question']], boundary, limit)
            score.verify_boundary(trace, boundary)
            if steps is not None:
                check_step(steps[mask][i], trace['prediction'],
                           dict(trace, tokens=trace['tokens'][:1], steps=1))
                if trace['boundary'] != steps[mask][i]['boundary']:
                    raise ValueError('Boundary changed')
                trace['status'] = probe.classify(chat.tokenizer, trace['tokens'], ref['question'])
            rows[mask][i] = trace
            if i % 2 == int(reverse):
                other = p
            else:
                tv = float((p - other).abs().sum() / 2)
                rows[mask][i | 1]['first_tv'] = tv
                rows[mask][i & ~1]['first_tv'] = 0.
        state['pairs'].append(dict(mask=mask, start=j, rows=rows[mask][j:j+2]))
        state['peak'] = max(state['peak'], probe.torch.cuda.max_memory_allocated())
        state['reserved'] = max(state['reserved'], probe.torch.cuda.max_memory_reserved())
        save_progress(progress, state)
        probe.progress(f'{mask} pair {n+1}/{len(plan)}')
    return rows, state['peak'], state['reserved']


def paired_steps(paths, score, off, refs, boundary):
    a, b = (json.loads(path.read_bytes()) for path in paths)
    for reverse, run_data in enumerate((a, b)):
        if (run_data['protocol'] != 'sites-v1' or run_data['limit'] != 1
                or run_data['reverse'] is not bool(reverse) or run_data['sources'] != list(ARCHIVES)
                or not 0 < run_data['peak'] <= run_data['reserved'] <= score.probe.CAP):
            raise ValueError('Step protocol mismatch')
    rows = a['rows']
    if rows != b['rows'] or set(rows) != set(MASKS):
        raise ValueError('Incomplete or order-dependent observations')
    for mask, group in rows.items():
        for trace, ref in zip(group, refs, strict=True):
            if trace['steps'] != 1 or len(trace['tokens']) != 1:
                raise ValueError('Not a single step')
            check_trace(mask, trace, ref, off[ref['question']])
            score.verify_boundary(trace, boundary)
            if ref['arm'] == 'baseline':
                base = trace
                if trace['first_tv'] != 0:
                    raise ValueError('Baseline distance changed')
            tv = trace['first_tv']
            delta = abs(trace['boundary']['probability'] - base['boundary']['probability'])
            if (not 0 <= tv <= 1 or delta > tv + 1e-12
                    or (trace['logits'] == base['logits'] and (tv or trace['boundary'] != base['boundary']))
                    or (mask == 'both' and tv != ref['first_tv'])):
                raise ValueError('Inconsistent distance')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Continue from matching completed pairs')
    parser.add_argument('--steps', nargs=2, type=Path, help='Verified step pair for full generation')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    progress = args.output.with_name(args.output.name + '.partial')
    if progress.exists() != args.resume:
        parser.error('Use --resume only with an existing partial run')
    history_preflight.run()
    from scripts import score_spora_history_intervention as score
    tok = score.verified_tokenizer()
    off, refs = references(score, tok)
    boundary, = tok.encode('</think>', add_special_tokens=False)
    steps = paired_steps(args.steps, score, off, refs, boundary) if args.steps else None
    del tok
    probe = score.probe
    chat = probe.load_frozen()
    if chat.tokenizer.encode('</think>', add_special_tokens=False) != [boundary]:
        raise ValueError('Boundary mismatch')
    with probe.torch.inference_mode():
        rows, peak, reserved = run(score, chat, off, refs, boundary, args.reverse, steps,
                                   progress=progress, resume=args.resume)
    result = dict(protocol='sites-v1', reverse=args.reverse, sources=ARCHIVES,
                  limit=probe.LIMIT if steps else 1, rows=rows,
                  peak=peak, reserved=reserved)
    publish_result(args.output, progress, result)


if __name__ == '__main__':
    main()

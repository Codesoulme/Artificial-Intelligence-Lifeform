"""Frozen CPU first-token transmission from bound, paired split history pages."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

from scripts import history_split_progress as progress
from scripts import history_compact_cpu as compact

if __name__ == '__main__' and sys.platform == 'win32' and not {'-h', '--help'}.intersection(sys.argv):
    if '--compact' in sys.argv:
        compact.check('before imports', 1664)
    else:
        progress.preflight()

import torch

from scripts import history_demand as demand
from scripts import history_site_ablation as sites
from scripts import history_sites_cpu as cpu
from spora.open_base_memory import addressed_memory_controls


MANIFEST = '1208e5c3dd601818a979c1f568e0d137ac3e79bacb5a78010cc2cba12cde74e3'
QUESTION = '第41条记录中提到的饮品是什么？'
MODES = ('raw', 'split')


@contextmanager
def observe_read(reader, expected, replacements, digest):
    seen = []

    def wrap(i, native):
        def read(x, query, recent):
            # Reproduce the native contiguous reduction, not the strided page column's reduction.
            address = expected[i][1].contiguous()
            if (i != len(seen) or query.shape != recent.shape or query.ndim != 2
                    or not torch.equal(query, torch.nn.functional.normalize(address.to(query), dim=-1).expand_as(query))):
                raise ValueError('Unexpected read order, shape or address')
            used = recent if replacements is None else replacements[i].to(recent).expand_as(recent)
            if not torch.isfinite(used).all():
                raise ValueError('Invalid reader input')
            seen.append(dict(raw=digest(recent), used=digest(used), positions=len(query)))
            return native(x, query, used)
        return read

    with ExitStack() as stack:
        for i, site in enumerate(reader.native_sites):
            stack.enter_context(patch.object(site, 'read_retrieved', wrap(i, site.read_retrieved)))
        yield seen
    if len(seen) != 2:
        raise ValueError('Expected two reader interventions')


def sample(probe, chat, state, page, key, selected, reverse, output):
    controls, _ = addressed_memory_controls(chat.organism, state, key, demand.COLUMN)
    args = dict(memory_state=state, current_only=False, **controls)
    expected = [(m[None], k[:, demand.COLUMN].reshape(1, -1)) for m, _, k in page]
    replacements = [v[:, demand.COLUMN].reshape(1, -1) for v in selected]
    traces = {}
    for mode in MODES[::-1] if reverse else MODES:
        vectors = replacements if mode == 'split' else None
        scores = []

        def capture_logits(module, inputs, result):
            scores.append(result.logits[0, -1].detach().float().cpu().contiguous().numpy().tobytes())

        with chat.base.register_forward_hook(capture_logits):
            with observe_read(chat.decoder.reader, expected, vectors, probe.digest) as seen:
                trace, (p, _) = probe.capture(chat, QUESTION, args, expected, limit=1)
        raw, = scores
        progress.score_bytes(output, trace['logits'], raw)
        if int(p.argmax()) != trace['tokens'][0]:
            raise ValueError('Unexpected greedy choice')
        for site, observation in zip(trace['sites'], seen, strict=True):
            # capture computes matrix @ query, not the vector passed to the native site.
            site['matrix_read'] = site.pop('read')
            site.update(observation)
        traces[mode] = trace
    for a, b in zip(traces['raw']['sites'], traces['split']['sites'], strict=True):
        if (any(a[k] != b[k] for k in ('address', 'bank', 'matrix_read', 'raw', 'positions'))
                or a['raw'] != a['used'] or b['raw'] == b['used']):
            raise ValueError('Unmatched reader inputs or missing intervention')
    return traces


def finish(output, rows):
    for traces in rows.values():
        probs = {}
        for arm, pair in traces.items():
            probs[arm] = {}
            for mode, trace in pair.items():
                data = progress.score_bytes(output, trace['logits'])
                scores = torch.frombuffer(bytearray(data), dtype=torch.float32)
                if not torch.isfinite(scores).all() or trace['tokens'] != [int(scores.argmax())]:
                    raise ValueError('Invalid stored scores')
                probs[arm][mode] = scores.double().softmax(-1)
        compare(traces, probs)


def compare(traces, probs):
    if set(traces) != set(demand.CHANGES) or set(probs) != set(traces):
        raise ValueError('Incomplete comparison')
    ref = traces['baseline']['raw']
    for arm, row in traces.items():
        for mode in MODES:
            trace = row[mode]
            if (trace['prompt'] != ref['prompt'] or len(trace['sites']) != 2
                    or any(a['address'] != b['address'] for a, b in zip(trace['sites'], ref['sites'], strict=True))):
                raise ValueError('Unmatched prompt or historical address')
            trace['tv'] = float((probs[arm][mode] - probs['baseline'][mode]).abs().sum() / 2)


def summarize(rows):
    if set(rows) != set(demand.SPLIT_LABELS):
        raise ValueError('Incomplete group set')
    return {label: {arm: [(arms[arm][m]['tv'], arms[arm][m]['tokens'][0]) for m in MODES]
                    for arm in demand.CHANGES} for label, arms in rows.items()}


def metadata(probe, use_compact=False):
    from scripts import history_row_loader
    sources = (probe, cpu, compact, history_row_loader, demand, demand.replay, demand.bound, demand.bound.study, progress,
               sites, probe.runtime, probe.loader)
    return dict(manifest=MANIFEST, base=probe.loader.WEIGHT_SHA, pins=list(probe.PINS),
                torch=torch.__version__, question=QUESTION, compact=use_compact,
                code=[sha256(Path(f).read_bytes()).hexdigest() for f in
                      [__file__, *(m.__file__ for m in sources)]])


def start(score, reverse, output, use_compact=False):
    probe = score.probe
    root = probe.ROOT / 'history-split-pairs-20261218-a'
    raw = (root / 'bindings.json').read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise demand.bound.UnboundPage('Unexpected experiment manifest')
    manifest = json.loads(raw)
    tok = score.verified_tokenizer()
    question_tokens = tok.encode(QUESTION, add_special_tokens=False)
    del tok
    chat = compact.load(probe) if use_compact else cpu.load_cpu(probe)
    if (chat.tokenizer.encode(QUESTION, add_special_tokens=False) != question_tokens
            or tuple(chat.decoder.layer_indices) != (5, 17)):
        raise ValueError('Tokenizer or layer mismatch')
    groups, refs = demand.split_reference(probe.ROOT / 'history-prefix-holdout-20261218-a', probe, chat.organism)
    demand.check_pairs(manifest, refs)

    @torch.no_grad()
    def run(label, arm):
        name = f'{label}-{arm}'
        _, state, page, key, selected, route, restores, _ = demand.prepare_page(
            root, probe, chat.organism, name, groups[label], arm, manifest[name])
        if route != 'split' or restores != 1:
            raise ValueError('Changed numerical decision')
        return sample(probe, chat, state, page, key, selected, reverse, output)

    return run


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--compact', action='store_true')
    opts = parser.parse_args()
    if torch.version.cuda is not None:
        raise RuntimeError('Require CPU-only build')
    torch.set_num_threads(1)
    from scripts import score_spora_history_intervention as score
    meta = dict(metadata(score.probe, opts.compact), reverse=opts.reverse)
    rows = progress.collect(opts.output, meta, demand.SPLIT_LABELS, demand.CHANGES, MODES,
                            opts.resume, lambda: start(score, opts.reverse, opts.output, opts.compact),
                            lambda rows: finish(opts.output, rows))
    print(sites.signature(rows))


if __name__ == '__main__':
    main()

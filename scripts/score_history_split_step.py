"""Verify first-token archives against independently replayed input pages on CPU."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from scripts import history_split_step as step
from scripts import history_demand as demand


def validate_pair(left, right, meta):
    if (left.get('reverse') is not False or right.get('reverse') is not True
            or left != dict(right, reverse=False)):
        raise ValueError('Expected matching forward and reverse archives')
    if {k: v for k, v in left.items() if k not in ('rows', 'reverse')} != meta:
        raise ValueError('Unexpected protocol or source revision')
    rows = left['rows']
    if set(rows) != set(demand.SPLIT_LABELS):
        raise ValueError('Incomplete split cohort')
    for cases in rows.values():
        if set(cases) != set(demand.CHANGES):
            raise ValueError('Incomplete arms')
        for arm, pair in cases.items():
            if set(pair) != set(step.MODES):
                raise ValueError('Incomplete modes')
            for mode, trace in pair.items():
                ref = cases['baseline'][mode]
                tokens, tv = trace['tokens'], trace['tv']
                if (trace['steps'] != 1 or len(tokens) != 1 or type(tokens[0]) is not int
                        or not 0 <= tokens[0] < 151936 or len(trace['sites']) != 2
                        or not 0 <= tv <= 1 or (arm == 'baseline' and tv != 0)
                        or (ref['logits'] == trace['logits'] and (tv or tokens != ref['tokens']))):
                    raise ValueError('Invalid first-step observation')
    return rows


def verify_reads(pair, probe, prompt, page, selected):
    for mode, trace in pair.items():
        if trace['prompt'] != probe.digest(prompt):
            raise ValueError('Unexpected prompt')
        for obs, (matrix, _, keys), recovered in zip(trace['sites'], page, selected, strict=True):
            k = keys[:, demand.COLUMN].reshape(1, -1).contiguous()
            q = torch.nn.functional.normalize(k, dim=-1)
            # Recreate the full sequence read. Its reduction need not equal single-column matmul.
            positions = prompt.size(1)
            raw = torch.bmm(matrix[None], q[:, :, None].expand(-1, -1, positions))[0].T
            used = raw if mode == 'raw' else recovered[:, demand.COLUMN].float().expand_as(raw)
            fields = dict(address=probe.digest(k), bank=probe.digest(matrix[None]), positions=positions,
                          raw=probe.digest(raw), used=probe.digest(used),
                          matrix_read=probe.digest(torch.bmm(matrix[None], q[:, :, None])))
            if (any(obs[k] != v for k, v in fields.items()) or not math.isfinite(obs['norm'])
                    or obs['norm'] <= 0 or len(obs['residual']) != 64):
                raise ValueError('Reader inputs do not match reconstructed page')


@torch.no_grad()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs=2, type=Path)
    parser.add_argument('--compact', action='store_true')
    args = parser.parse_args()
    if torch.version.cuda is not None:
        raise RuntimeError('Use CPU-only torch')
    torch.set_num_threads(1)
    from scripts import score_spora_history_intervention as score
    from scripts.deepseek_spora_delayed_fact_audit import load_individual_from_verified_checkpoint
    probe = score.probe
    meta = step.metadata(probe, args.compact)
    rows = validate_pair(*(json.loads(p.read_bytes()) for p in args.archives), meta)
    for path in args.archives:
        step.progress.verify_scores(path, rows)
    root = probe.ROOT / 'history-split-pairs-20261218-a'
    data = (root / 'bindings.json').read_bytes()
    if sha256(data).hexdigest() != step.MANIFEST:
        raise ValueError('Changed source bindings')
    manifest = json.loads(data)
    tok = score.verified_tokenizer()
    prompt = tok.apply_chat_template([dict(role='user', content=step.QUESTION)], tokenize=True,
                                     add_generation_prompt=True, return_tensors='pt')
    model, _ = load_individual_from_verified_checkpoint(probe.CHECKPOINT)
    model.eval().requires_grad_(False)
    groups, refs = demand.split_reference(probe.ROOT / 'history-prefix-holdout-20261218-a', probe, model)
    demand.check_pairs(manifest, refs)
    for label, order in groups.items():
        for arm in demand.CHANGES:
            name = f'{label}-{arm}'
            events, _ = demand.replay.archive(root, name, order, arm, probe.PINS[0], manifest[name],
                                              event_fn=demand.event)
            snaps = {n: demand.replay.restore(probe, model, events, n)[1] for n in (32, 64)}
            tails = {n: events[n-1]['sha256'] for n in snaps}
            receipts = manifest[name]['receipts']
            page, rev = snaps[64]
            _, _, rejected = demand.bound.checked_read(page, rev, receipts['64'])
            selected, _, details = demand.replay.split_read(snaps, receipts, tails)
            if not rejected or details['fallback']:
                raise ValueError('Incorrect split decision')
            verify_reads(rows[label][arm], probe, prompt, page, selected)
    print('positions', prompt.size(1), 'rows digest', step.sites.signature(rows))
    print(json.dumps(step.summarize(rows), sort_keys=True))
    choices = {t['tokens'][0] for arms in rows.values() for pair in arms.values() for t in pair.values()}
    print(json.dumps({i: tok.decode([i]) for i in sorted(choices)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

"""Paired CUDA generation from CPU-replayed, bound pages. Local synthetic records only."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from scripts import history_preflight as checks
from scripts import history_site_ablation as sites


@contextmanager
def intervene(reader, expected, replacements, probe):
    seen = []
    torch = probe.torch
    queries = [torch.nn.functional.normalize(k.contiguous().cuda(), dim=-1) for _, k in expected]

    def wrap(i, native):
        def read(x, query, recent):
            if (len(seen) % 2 != i or query.shape != recent.shape or query.ndim != 2
                    or not torch.equal(query, queries[i].expand_as(query))):
                raise ValueError('Unexpected reader address or order')
            used = recent if replacements is None else replacements[i].to(recent).expand_as(recent)
            if not torch.isfinite(used).all():
                raise ValueError('Nonfinite read')
            seen.append([i, len(query), probe.digest(recent), probe.digest(used)])
            return native(x, query, used)
        return read

    with ExitStack() as stack:
        for i, site in enumerate(reader.native_sites):
            stack.enter_context(patch.object(site, 'read_retrieved', wrap(i, site.read_retrieved)))
        yield seen


def validate_reads(seen, steps, positions, mode):
    if len(seen) != steps * 2 or steps < 1:
        raise ValueError('Incomplete decode')
    for j, (site, count, raw, used) in enumerate(seen):
        if (site != j % 2 or count != (positions if j < 2 else 1)
                or (raw == used) != (mode == 'raw') or (j >= 4 and seen[j] != seen[j - 2])):
            raise ValueError('Unexpected per-token memory intervention')


def run_pair(step, probe, chat, model, page_data, reverse, positions):
    _, state, page, key, selected, route, restores, _ = page_data
    if route != 'split' or restores != 1:
        raise ValueError('Unexpected replay path')
    column = step.demand.COLUMN
    controls, _ = step.addressed_memory_controls(model, state, key, column)
    args = dict(memory_state=state, current_only=False, **controls)
    expected = [(m[None], k[:, column].reshape(1, -1)) for m, _, k in page]
    vectors = [v[:, column].reshape(1, -1).float().cuda() for v in selected]
    result = {}
    for mode in step.MODES[::-1] if reverse else step.MODES:
        with intervene(chat.decoder.reader, expected, vectors if mode == 'split' else None, probe) as seen:
            trace, _ = probe.capture(chat, step.QUESTION, args, expected, limit=probe.LIMIT)
        validate_reads(seen, trace['steps'], positions, mode)
        trace['reads'] = seen[:4]
        result[mode] = trace
    for a, b in zip(result['raw']['reads'], result['split']['reads']):
        if a[:3] != b[:3]:
            raise ValueError('Unmatched native input')
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--resume', action='store_true')
    opts = parser.parse_args()
    partial = Path(str(opts.output) + '.partial')
    if opts.output.exists() or partial.exists() != opts.resume:
        raise ValueError('Check output and resume paths')
    checks.check('before torch', 6144)
    from scripts import history_split_step as step
    from scripts import score_spora_history_intervention as score
    from scripts.deepseek_spora_delayed_fact_audit import load_individual_from_verified_checkpoint
    probe, torch, demand = score.probe, step.torch, step.demand
    torch.set_num_threads(1)
    free, total = torch.cuda.mem_get_info()
    checks.check('before CUDA load', 5632, vram=free, vram_min=4352)
    torch.cuda.set_per_process_memory_fraction(3840 * checks.MIB / total)
    root = probe.ROOT / 'history-split-pairs-20261218-a'
    raw = (root / 'bindings.json').read_bytes()
    if sha256(raw).hexdigest() != step.MANIFEST:
        raise ValueError('Unexpected pages')
    manifest = json.loads(raw)
    tok = score.verified_tokenizer()
    prompt = tok.apply_chat_template([dict(role='user', content=step.QUESTION)], tokenize=True,
                                     add_generation_prompt=True, return_tensors='pt')
    del tok
    order = -1 if opts.reverse else 1
    plan = [(label, arm) for label in demand.SPLIT_LABELS[::order] for arm in tuple(demand.CHANGES)[::order]]
    meta = dict(step.metadata(probe), reverse=opts.reverse, limit=probe.LIMIT, prompt=probe.digest(prompt),
                gpu=torch.cuda.get_device_name(), source=sha256(Path(__file__).read_bytes()).hexdigest())
    protocol = sites.signature([meta, plan])
    state = sites.restore(partial, protocol, plan) if opts.resume else dict(protocol=protocol, pairs=[])
    if len(state['pairs']) < len(plan):
        model, _ = load_individual_from_verified_checkpoint(probe.CHECKPOINT)
        model.eval().requires_grad_(False)
        groups, refs = demand.split_reference(probe.ROOT / 'history-prefix-holdout-20261218-a', probe, model)
        demand.check_pairs(manifest, refs)
        checks.check('verified', 5376, vram=torch.cuda.mem_get_info()[0], vram_min=4352)
        chat = probe.runtime.load_structural_free_chat(checkpoint=probe.CHECKPOINT,
                                                       base_loader=probe.loader.load_full_streamed)
        chat.persist_structural_profile = False
        if tuple(chat.decoder.layer_indices) != (5, 17):
            raise ValueError('Unexpected read sites')
        chat.base.register_forward_pre_hook(probe.guard_forward)
        chat.decoder.eval().requires_grad_(False)
        chat.organism.eval().requires_grad_(False)
        with torch.no_grad():
            for label, arm in plan[len(state['pairs']):]:
                name = f'{label}-{arm}'
                page = demand.prepare_page(root, probe, model, name, groups[label], arm, manifest[name])
                rows = run_pair(step, probe, chat, model, page, opts.reverse, prompt.size(1))
                if any(row['prompt'] != meta['prompt'] for row in rows.values()):
                    raise ValueError('Unexpected generated prompt')
                state['pairs'].append(dict(mask=label, start=arm, rows=rows))
                sites.save_progress(partial, state)
                print(name, {k: v['steps'] for k, v in rows.items()}, flush=True)
    print('peak bytes', torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
    sites.publish_result(opts.output, partial, dict(meta, pairs=state['pairs']))


if __name__ == '__main__':
    main()

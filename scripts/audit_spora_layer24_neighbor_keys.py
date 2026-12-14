"""Select bounded layer-24 keys from an adjacent layer's prefill attention."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_layer24_opening_window import (
    EARLY, RECENT, BUDGET, FILES, MODEL, POSITIONS, AutoTokenizer, cached_panel,
    digest, evidence_positions, exact_layer24_rows, extend_positions, frozen_digest,
    grade, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    reply, store_json, torch, using,
)
from spora.research_recurrent_decode import attention_block
from torch.nn import functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb


LOOKBACK = 12
OLD_BUDGET = 48


def ranked_history(query, keys, groups, scale, recent_start, budget):
    """Rank an older prefix by its best actual attention probability."""
    length = keys.shape[-2]
    key_positions = torch.arange(length, device=keys.device)
    query_positions = key_positions[-query.shape[-2]:]
    scores = (query.float() @ keys.repeat_interleave(groups, dim=1).float().transpose(-2, -1)) * scale
    scores.masked_fill_(key_positions > query_positions[:, None], -torch.inf)
    weights = scores.softmax(-1).amax(dim=(0, 1, 2))
    return weights[:recent_start].argsort(descending=True, stable=True)[:budget].sort().values


def bounded_reply(decoder, tokenizer, anchor, target, trial, strategy):
    length = len(trial['ids'])
    recent_start = max(0, length - RECENT)
    budget = min(OLD_BUDGET, recent_start)
    device = decoder.base.device
    old = torch.empty(0, device=device, dtype=torch.long)
    stats, visited = {}, []

    def collect(module, _args, kwargs, _output):
        nonlocal old
        positions = kwargs['cache_position']
        if positions.numel() != length or int(positions[0]) != 0:
            return
        if strategy == 'spaced':
            old = torch.arange(budget, device=device) * recent_start // budget if budget else old
            return
        hidden = kwargs['hidden_states'][:, -LOOKBACK:].to(module.qkv.weight.dtype)
        query_size = module.sizes[0]
        query = F.linear(hidden, module.qkv.weight[:query_size], module.qkv.bias[:query_size])
        query = query.unflatten(-1, (-1, module.head_dim)).transpose(1, 2)
        cos, sin = (tensor[..., -query.shape[-2]:, :] for tensor in kwargs['position_embeddings'])
        query, _ = apply_rotary_pos_emb(query, query, cos, sin)
        keys = kwargs['past_key_values'].layers[module.layer_idx].keys
        if keys.shape[-2] != length:
            raise ValueError('Anchor does not expose the full prefill history')
        old = ranked_history(query, keys, module.num_key_value_groups, module.scaling, recent_start, budget)

    def select(positions):
        return (positions >= length) & (positions < length + EARLY)

    def retain(positions):
        recent = (positions >= recent_start) & (positions < length + EARLY)
        return recent | torch.isin(positions, old)

    hook = anchor.register_forward_hook(collect, with_kwargs=True)
    try:
        with exact_layer24_rows(target, select, retain=retain, visited=visited, stats=stats):
            output = reply(decoder, tokenizer, trial['history'], trial['question'], device='cuda',
                           deepseek=True, limit=BUDGET, eos=[tokenizer.eos_token_id],
                           expected_prompt=trial['ids'])
    finally:
        hook.remove()
    expected = list(range(length, length + min(EARLY, max(0, len(output['token_ids']) - 1))))
    if len(old) != budget or visited != expected or stats['max_positions'] > RECENT + budget + EARLY:
        raise ValueError('The bounded read violated its prefill selection or decode budget')
    chosen = old.tolist()
    evidence = set(evidence_positions(tokenizer, trial))
    evidence = {position for position in evidence if position < recent_start}
    return {**output, 'score': grade(output, trial['case']), 'memory': stats,
            'selected_old': chosen, 'old_evidence_total': len(evidence),
            'old_evidence_retained': len(evidence.intersection(chosen))}


def summarize(rows):
    counts = Counter()
    for row in rows:
        counts['trials'] += 1
        counts['passed'] += row['score']['passed']
        counts['first_field'] += row['score']['required'][0]
        counts['second_field'] += row['score']['required'][1]
        counts['stale'] += any(row['score']['forbidden_present'])
        counts['old_evidence_total'] += row['old_evidence_total']
        counts['old_evidence_retained'] += row['old_evidence_retained']
    return dict(counts)


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(2)
    model_files = (args.checkpoint, *(MODEL / name for name in FILES),
                   *(directory / name for directory in (args.layer22, args.layer24)
                     for name in ('attention.pt', 'comparison.json')))
    source_files = (*model_files, Path(__file__),
                    Path('scripts/audit_spora_layer24_opening_window.py'),
                    Path('scripts/audit_spora_layer24_revision_trace.py'), args.phase / 'result.json',
                    args.opening / 'result.json',
                    *(args.cross_domain / name for name in
                      ('cases.json', 'layers22_24.json', 'contextual-rating-rescore.json')))
    sources = {path: digest(path) for path in source_files}
    prior = json.loads((args.phase / 'result.json').read_text(encoding='utf-8'))
    opening = json.loads((args.opening / 'result.json').read_text(encoding='utf-8'))
    previous = {Path(path).resolve(): sha for path, sha in opening['sources'].items()}
    if any(previous.get(path.resolve()) != sources[path] for path in model_files):
        raise ValueError('The opening window used a different model')
    if opening['recent'] != RECENT or opening['opening_queries'] != EARLY:
        raise ValueError('The reference uses a different recent range or opening window')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    trials, anchors = cached_panel(tokenizer, args.cross_domain, prior)
    for trial, row in zip(trials, opening['bounded_panel']['recent_only'], strict=True):
        if (trial['case']['dialogue'], trial['order'], trial['variant']) != (
                row['dialogue'], row['order'], row['variant']):
            raise ValueError('The bounded references use a different evaluation panel')
    args.output.mkdir(parents=True, exist_ok=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    layers = load_recurrent_replacements(decoder, (args.layer22, args.layer24), sources[args.checkpoint])
    if tuple(layers) != (22, 24):
        raise ValueError('Expected the two recurrent layers that generated the reference')
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != opening['individual_sha256'] or identity != prior['individual_sha256']:
        raise ValueError('The reference used a different individual')
    anchor = attention_block(decoder, 23).self_attn
    base.lm_head.to(base.device)
    torch.cuda.empty_cache()
    results = {}
    with using(layers, 'recurrent'):
        for strategy in ('spaced', 'neighbor'):
            rows = []
            for trial, reference in zip(trials, anchors, strict=True):
                output = bounded_reply(decoder, tokenizer, anchor, layers[24][1], trial, strategy)
                rows.append({'dialogue': trial['case']['dialogue'], 'order': trial['order'],
                             'variant': trial['variant'], 'group': reference['group'],
                             'dense_passed': reference['grade']['passed'], **output})
            results[strategy] = rows
            print(strategy, summarize(rows), flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('Frozen source files or individual changed')
    store_json(args.output / 'result.json', {
        'rows': results, 'summary': {key: summarize(rows) for key, rows in results.items()},
        'old_budget': OLD_BUDGET, 'lookback': LOOKBACK, 'recent': RECENT, 'opening_queries': EARLY,
        'individual_sha256': identity, 'sources': {str(path): sha for path, sha in sources.items()},
        'seconds': perf_counter() - start, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'layer24', 'cross_domain', 'phase', 'opening', 'output'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())

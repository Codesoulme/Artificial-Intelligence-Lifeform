"""Localize the layer-24 revision regression to history or answer attention."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import re
from time import perf_counter
from unicodedata import normalize

from torch.nn import functional as F

from scripts.audit_spora_field_evidence_distance import (
    BALANCED_ORDERS, BUDGET, FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions,
    format_score, frozen_digest, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    prepare, reply, store_json, torch, using,
)
from spora.research_recurrent_decode import DynamicCache


ARMS = ('layer22', 'layers22_24', 'layer24_recent', 'exact_history', 'exact_answer', 'exact_full')


def exact_outputs(query, keys, values, positions, groups, scale, *, key_positions=None):
    """Restore exact GQA output at absolute query positions on one causal stream."""
    query_rows = positions.numel()
    if query.shape[-2] != query_rows:
        raise ValueError('Query and absolute positions differ')
    if key_positions is None:
        key_positions = torch.arange(keys.shape[-2], device=query.device)
    if key_positions.shape != (keys.shape[-2],):
        raise ValueError('The key cache and its absolute positions differ')
    allowed = key_positions[None, :] <= positions[:, None]
    return F.scaled_dot_product_attention(query, keys.repeat_interleave(groups, dim=1),
                                          values.repeat_interleave(groups, dim=1),
                                          attn_mask=allowed, scale=scale)


@contextmanager
def layer24_patch(layer, arm, boundary):
    if arm in ('layer22', 'layers22_24'):
        yield
        return
    if arm == 'layer24_recent':
        was_far = layer.include_far
        layer.include_far = False
        try:
            yield
        finally:
            layer.include_far = was_far
        return

    def selector(locations):
        if arm == 'exact_full':
            return torch.ones_like(locations, dtype=torch.bool)
        return locations >= boundary if arm == 'exact_answer' else locations < boundary

    with exact_layer24_rows(layer, selector):
        yield


@contextmanager
def exact_layer24_rows(layer, selector, *, visited=None, retain=None, stats=None):
    """Capture the exact causal history and restore only selected layer-24 query rows."""
    groups = layer.source.num_key_value_groups
    keys = values = key_positions = None
    seen = 0

    def apply(_core, inputs, kwargs, output):
        nonlocal keys, values, key_positions, seen
        query, key, value = inputs
        previous = kwargs.get('state')
        start = 0 if previous is None else previous.length
        if previous is None:
            keys = values = key_positions = None
            seen = 0
        if seen != start:
            raise ValueError('Attention capture changed its absolute sequence')
        locations = torch.arange(start, start + query.shape[-2], device=query.device)
        seen += query.shape[-2]
        if retain is not None:
            kept = retain(locations)
            if kept.shape != locations.shape or kept.dtype != torch.bool:
                raise ValueError('The retention policy needs one Boolean per source position')
            kept = kept.nonzero().flatten()
            current_positions = locations.index_select(0, kept)
            key = key.index_select(-2, kept)
            value = value.index_select(-2, kept)
            key_positions = (current_positions if key_positions is None
                             else torch.cat((key_positions, current_positions)))
        if keys is None:
            keys, values = key, value
        elif key.shape[-2]:
            keys = torch.cat((keys, key), dim=-2)
            values = torch.cat((values, value), dim=-2)
        if stats is not None:
            tensors = (keys, values) if key_positions is None else (keys, values, key_positions)
            size = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
            stats['max_bytes'] = max(stats.get('max_bytes', 0), size)
            stats['max_positions'] = max(stats.get('max_positions', 0), keys.shape[-2])
        zone = selector(locations)
        if zone.shape != locations.shape or zone.dtype != torch.bool:
            raise ValueError('The intervention selector must return a Boolean configuration per query')
        selected = zone.nonzero().flatten()
        if not selected.numel():
            return output
        if visited is not None:
            visited.extend(locations[selected].tolist())
        patch = exact_outputs(query.index_select(-2, selected), keys, values, locations[selected],
                              groups, layer.source.scaling, key_positions=key_positions)
        mixed, hidden = output
        restored = mixed.clone()
        restored.index_copy_(-2, selected, patch.to(mixed.dtype))
        return restored, hidden

    handle = layer.core.register_forward_hook(apply, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


def trial_cases(directory, tokenizer):
    cases = json.loads((directory / 'cases.json').read_text(encoding='utf-8'))['cases']
    output = json.loads((directory / 'layers22_24.json').read_text(encoding='utf-8'))['rows']
    rescued = json.loads((directory / 'contextual-rating-rescore.json').read_text(encoding='utf-8'))['layers22_24']['changed']
    excludes = {(row['dialogue'], row['label']) for row in rescued if row['score']['passed']}
    trials = []
    for case, previous, scheduled in zip(cases, output, prepare(tokenizer, cases, BALANCED_ORDERS), strict=True):
        if case != previous['case']:
            raise ValueError('Diagnostic cases differ from the reference run')
        bad = [label for label, choice in previous['outputs'].items()
               if not choice['score']['passed'] and (case['dialogue'], label) not in excludes]
        requested = [*bad, 'both_near'] if bad else []
        for label, history, question, ids in scheduled:
            if label not in requested:
                continue
            formatted = tokenizer.apply_chat_template([*history, {'role': 'user', 'content': question}],
                                                       tokenize=False, add_generation_prompt=True) + '</think>\n\n'
            offsets = tokenizer(formatted, add_special_tokens=False, return_offsets_mapping=True)
            if offsets['input_ids'] != ids:
                raise ValueError('Question span refers to different tokenization')
            left = formatted.rfind(question)
            if left < 0:
                raise ValueError('Could not locate the last user question')
            boundary = next(index for index, (_, end) in enumerate(offsets['offset_mapping']) if end > left)
            if not 0 < boundary < len(ids) or len(ids) + BUDGET > POSITIONS:
                raise ValueError('Invalid diagnostic boundary')
            trials.append({'case': case, 'order': label, 'failure_case': label in bad,
                           'history': history, 'question': question, 'ids': ids, 'boundary': boundary})
    if (sum(item['failure_case'] for item in trials), sum(not item['failure_case'] for item in trials)) != (3, 2):
        raise ValueError('Expected the three substantive errors and two matched near controls')
    return trials


def margin_probe(decoder, tokenizer, trial):
    """Read the true/new and old logits at the first shared-prefix rating fork."""
    actual = trial['case']['values'][0]
    stale = trial['case']['old_values'][0]
    variants = [tokenizer.encode(f'评分为{value}', add_special_tokens=False) for value in (actual, stale)]
    fork = next((i for i, (a, b) in enumerate(zip(*variants)) if a != b), None)
    if fork is None or fork == 0:
        raise ValueError('Expected differing ratings after a shared prefix')
    left, right = (token[fork] for token in variants)
    ids = trial['ids'] + variants[0][:fork]
    tokens = torch.tensor([ids], device=decoder.base.device)
    scores = decoder(input_ids=tokens, use_cache=True, past_key_values=DynamicCache(config=decoder.base.config),
                     logits_to_keep=1).logits[0, -1].float()
    return {'updated': actual, 'stale': stale, 'fork': fork, 'updated_token': tokenizer.decode([left]),
            'stale_token': tokenizer.decode([right]), 'updated_rank': int((scores > scores[left]).sum()) + 1,
            'stale_rank': int((scores > scores[right]).sum()) + 1,
            'new_minus_old': float(scores[left] - scores[right])}


def grade(result, case):
    result = dict(result)
    text = normalize('NFKC', result['answer'])
    result['answer'] = re.sub(r'(评分\s*(?:为|是|:)?\s*)([0-5](?:\.[0-9])?)(?=\s*(?:[,，;；。]|$))',
                              r'\1\2分', text)
    stale = case['old_values'] if case.get('dual', False) else case['old_values'][:1]
    return format_score(result, case['values'], stale)


@torch.inference_mode()
def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    paths = (Path(__file__), Path('scripts/audit_spora_field_evidence_distance.py'),
             args.checkpoint, *(MODEL / name for name in FILES),
             *(layer / name for layer in (args.layer22, args.layer24) for name in ('attention.pt', 'comparison.json')),
             *(args.reference / name for name in ('cases.json', 'layers22_24.json', 'contextual-rating-rescore.json')))
    sources = {p: digest(p) for p in paths}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    trials = trial_cases(args.reference, tokenizer)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    candidates = load_recurrent_replacements(decoder, (args.layer22, args.layer24), sources[args.checkpoint])
    if tuple(candidates) != (22, 24):
        raise ValueError('Expected the independent layer 22 and 24 candidates')
    layer = candidates[24][1]
    identity = frozen_digest(runtime.organism, runtime.state)
    torch.cuda.empty_cache()
    base.lm_head.to(base.device)
    results = {}
    for arm in ARMS:
        layers = {22: candidates[22]} if arm == 'layer22' else candidates
        rows = []
        counts = Counter()
        with using(layers, 'recurrent'):
            for trial in trials:
                with layer24_patch(layer, arm, trial['boundary']):
                    answer = reply(decoder, tokenizer, trial['history'], trial['question'], device='cuda',
                                   deepseek=True, limit=BUDGET, eos=[tokenizer.eos_token_id],
                                   expected_prompt=trial['ids'])
                with layer24_patch(layer, arm, trial['boundary']):
                    fork = margin_probe(decoder, tokenizer, trial)
                marks = grade(answer, trial['case'])
                group = 'failure' if trial['failure_case'] else 'near_control'
                counts[f'{group}_count'] += 1
                counts[f'{group}_passed'] += marks['passed']
                counts[f'{group}_correct_value'] += marks['required'][0]
                counts[f'{group}_retained_value'] += marks['required'][1]
                row = {'dialogue': trial['case']['dialogue'], 'order': trial['order'], 'group': group,
                       'boundary': trial['boundary'], 'answer': answer, 'score': marks, 'first_fork': fork}
                rows.append(row)
        results[arm] = {'counts': dict(counts), 'rows': rows}
        store_json(args.output / f'{arm}.json', results[arm])
        print(arm, dict(counts), [r['first_fork']['new_minus_old'] for r in rows], flush=True)

    consistency = [a['answer']['token_ids'] == b['answer']['token_ids'] for a, b in
                   zip(results['layer22']['rows'], results['exact_full']['rows'], strict=True)]
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(p) != checksum for p, checksum in sources.items()):
        raise ValueError('A checkpoint or source changed during generation')
    store_json(args.output / 'result.json', {'arms': results, 'exact_full_token_identity': consistency,
               'sources': {str(p): value for p, value in sources.items()}, 'individual_sha256': identity,
               'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'layer24', 'reference', 'output'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())

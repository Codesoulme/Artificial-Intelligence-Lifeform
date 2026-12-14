"""Compare continued token supervision with semantic consistency between permutations."""

import argparse
import math
from pathlib import Path
from random import Random
import time

from torch.nn import functional as F

from deepseek_output_aligned_memory import sha, torch, write
from spora.language_training import atomic_save
from spora.research_lowrank_residual import ZeroInitLowRankLinear
from train_spora_native_offer_sft import (
    SEED, capture, grade, language_guard, memory_guard, next_choices, open_fixture, scores, task_rows,
)


STEPS = 120


def semantic_pairs(views, codes):
    mappings = []
    for first, second in views:
        first_semantics = [item[:2] for item in first.options]
        second_semantics = [item[:2] for item in second.options]
        if len(set(first_semantics)) != len(first_semantics) or set(first_semantics) != set(second_semantics):
            raise ValueError('Views must contain the same distinct decisions')
        mappings.append((codes[:len(first_semantics)], [codes[second_semantics.index(item)] for item in first_semantics]))
    return mappings


def js_divergence(logits, mappings):
    losses = []
    for i, (left, right) in enumerate(mappings):
        p = logits[2 * i, left].log_softmax(-1)
        q = logits[2 * i + 1, right].log_softmax(-1)
        mixture = torch.logaddexp(p, q) - math.log(2)
        losses.append(.5 * (F.kl_div(mixture, p, log_target=True, reduction='sum')
                            + F.kl_div(mixture, q, log_target=True, reduction='sum')))
    return torch.stack(losses).mean()


def train(model, layer, cache, pairs, guard, adapter, *, consistency):
    optimizer = torch.optim.AdamW((adapter.down, adapter.up), lr=.0004, weight_decay=0.)
    rng = Random(SEED + 1)
    trace, losses = [], []
    for step in range(1, STEPS + 1):
        selected = rng.sample(range(len(pairs)), 5)
        rows = [index for pair in selected for index in (2 * pair, 2 * pair + 1)]
        logits = scores(model, layer, cache['train'][rows])
        supervised = F.cross_entropy(logits, cache['train_targets'][rows].to(model.device))
        agreement = js_divergence(logits, [pairs[i] for i in selected])
        guard_rows = rng.sample(range(len(guard)), 4)
        reference = guard[guard_rows].to(model.device)
        replay = F.kl_div(scores(model, layer, cache['replay'][guard_rows]).log_softmax(-1), reference,
                          log_target=True, reduction='batchmean')
        loss = supervised + .7 * replay
        if consistency:
            loss = loss + .8 * agreement
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_((adapter.down, adapter.up), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append((float(supervised.detach()), float(agreement.detach()), float(replay.detach())))
        if step % 30 == 0:
            record = dict(step=step, task=sum(a for a, _, _ in losses) / len(losses),
                          semantic_js=sum(b for _, b, _ in losses) / len(losses),
                          ordinary_kl=sum(c for _, _, c in losses) / len(losses))
            trace.append(record)
            losses.clear()
            print('Fit', record, flush=True)
    return trace


@torch.no_grad()
def verify_forward(model, layer, raw_prompts, features, pad, label):
    _, reference = capture(model, layer, raw_prompts, pad, label)
    direct = model.lm_head(reference.to(model.device)).float()
    replay = scores(model, layer, features)
    difference = float((direct - replay).abs().max())
    if difference > .15 or not torch.equal(direct.argmax(-1), replay.argmax(-1)):
        raise ValueError('Reusing the residuals altered the native decision')
    return difference


def evaluate(live, layer, cache, views, codes, splits, guard):
    model = live.dialogue.decoder.base
    predictions = next_choices(model, layer, cache['held'], views, codes)
    report = {}
    start = 0
    with torch.no_grad():
        for name, pairs in splits.items():
            end = start + 2 * len(pairs)
            report[name], cutoff = grade(pairs, predictions[start:end], None if name == 'calibration' else cutoff)
            logits = scores(model, layer, cache['held'][start:end])
            report[name]['semantic_js'] = float(js_divergence(logits, semantic_pairs(pairs, codes)))
            start = end
        report['ordinary_reference_kl'] = float(F.kl_div(scores(model, layer, cache['replay']).cpu().log_softmax(-1),
                                                         guard, log_target=True, reduction='batchmean'))
    report['cutoff'] = cutoff
    report['ordinary'] = language_guard(live)
    report['memory'] = memory_guard(live)
    return report


def main(args):
    started = time.perf_counter()
    cache = torch.load(args.cache, map_location='cpu', weights_only=True)
    parent = torch.load(args.parent, map_location='cpu', weights_only=True)
    if parent['inputs'] != cache['inputs'] or parent['sources'] != cache['sources']:
        raise ValueError('Adapter and residual capture have different provenance')
    if any(sha(Path(path)) != digest for path, digest in parent['inputs'].items()):
        raise ValueError('Captured inputs changed on disk')
    parents = {str(path): sha(path) for path in (args.parent, args.cache)}
    args.output.mkdir(parents=True, exist_ok=False)
    database = args.output / 'retention.sqlite3'
    live = open_fixture(database)
    memory_hash = sha(database)
    if live.store.sources != parent['sources']:
        raise ValueError('Model fingerprint differs from the captured features')
    codes, train_views, splits = task_rows(live, args.active, args)
    actual = [view for pair in train_views for view in pair]
    held = [view for group in splits.values() for pair in group for view in pair]
    if ([view.ids for view in actual] != cache['train_prompts'] or [view.ids for view in held] != cache['held_prompts']
            or [view.answer for view in actual] != cache['train_targets'].tolist()):
        raise ValueError('Retained features no longer match the decision inputs')
    model, tokenizer = live.dialogue.decoder.base, live.dialogue.tokenizer
    layer = model.model.layers[-1]
    original = layer.mlp.projection
    if parent['layer'] != len(model.model.layers) - 1 or parent['module'] != 'mlp.projection':
        raise ValueError('The captured residuals support only the last-layer adapter')
    with torch.no_grad():
        guard = model.lm_head(cache['replay_reference'].to(model.device)).float().log_softmax(-1).cpu()
    mappings = semantic_pairs(train_views, codes)
    results = {}
    for mode in ('start', 'extra_tokens', 'semantic_consistency'):
        adapter = ZeroInitLowRankLinear(original, parent['rank'], parameter_dtype=torch.float32)
        with torch.no_grad():
            adapter.down.copy_(parent['down'])
            adapter.up.copy_(parent['up'])
        layer.mlp.projection = adapter
        history = (train(model, layer, cache, mappings, guard, adapter, consistency=mode == 'semantic_consistency')
                   if mode != 'start' else [])
        result = evaluate(live, layer, cache, held, codes, splits, guard)
        result['forward_error'] = verify_forward(model, layer, cache['held_prompts'][:4], cache['held'][:4],
                                                 tokenizer.pad_token_id, f'{mode} parity')
        if mode != 'start':
            checkpoint = args.output / f'{mode}.pt'
            atomic_save({**parent, 'down': adapter.down.detach().cpu(), 'up': adapter.up.detach().cpu(),
                         'cutoff': result['cutoff'], 'parent_sha256': parents[str(args.parent)], 'condition': mode}, checkpoint)
            result['adapter_sha256'] = sha(checkpoint)
        if sha(database) != memory_hash:
            raise ValueError('Memory retention bank was modified')
        layer.mlp.projection = original
        results[mode] = {**result, 'loss': history}
        print(mode, result['fresh'], 'memory', sum(row['correct'] for row in result['memory']), flush=True)
    if any(sha(Path(path)) != digest for path, digest in parents.items()):
        raise ValueError('The source adapter or retained residuals were modified')
    write(args.output / 'result.json', dict(conditions=results, steps=STEPS, sources=live.store.sources,
                                            parent_artifacts=parents, memory_sha256=memory_hash,
                                            seconds=time.perf_counter() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('active', 'training-review', 'training-negative-labels', 'held-review', 'held-negative-labels',
                 'parent', 'cache', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    main(parser.parse_args())

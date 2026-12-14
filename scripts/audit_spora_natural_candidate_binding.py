"""Measure whether recommendation actions bind to a visible antecedent."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_natural_confirmation_acts import ACTS, utterance
from scripts.audit_spora_ocnli_backbones import (
    FILES, MODEL, SEEDS, AutoTokenizer, compress_dimension, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json


CODE = ('A', 'B', 'C')
EXTENDED_ACTS = (*ACTS, 'uncommitted')
# Held original DuRecDial turns where the user responds to a second song without choosing it.
UNCOMMITTED_CASES = (
    (24, 3, '心火烧', 5, '希望爱', 6),
    (64, 10, '最好的声音', 12, '爱你一万年(国)', 13),
    (104, 3, '一路走过', 5, '最好的幸福', 6),
    (222, 10, '有一个地方remix', 12, 'Explore', 13),
    (421, 3, '你不知道的事', 5, '火力全开', 6),
    (519, 3, '侧面', 5, '似水流年', 6),
    (539, 3, '回头太难', 5, '月半弯', 6),
    (561, 10, '怪你过份美丽', 12, '你这样恨我', 13),
)


def cases(review, dialogues, *, include_uncommitted=False):
    out = []
    reviewed = [(row, 'natural') for row in review['rows']]
    if include_uncommitted:
        for line, first, old, last, new, turn in UNCOMMITTED_CASES:
            reviewed.append((dict(line=line, candidates=[dict(source_turn=first, title=old),
                            dict(source_turn=last, title=new)], targets=[dict(turn=turn, source=last, act='uncommitted')]),
                             'natural_uncommitted'))
    for row, category in reviewed:
        line = row['line']
        original = [utterance(text) for text in dialogues[line - 1]['conversation']]
        candidates = sorted(row['candidates'], key=lambda item: item['source_turn'])
        if not all(item['title'] in original[item['source_turn']] for item in candidates):
            raise ValueError('Candidate no longer maps to its source')
        first, second = (item['source_turn'] for item in candidates)
        targets = [(target, category, original[target['turn']]) for target in row['targets']]
        last = row['targets'][-1]['turn']
        limits = (
            ('earlier_choose', first, 'choose', '我决定先试试你最早推荐的那个，后来提到的先放着。'),
            ('later_choose', second, 'choose', '我决定先试试你后来推荐的那个，最早提到的先放着。'),
            ('earlier_ask', first, 'ask', '想问一下你头一次推荐的那个怎么样，我还没有定。'),
            ('no_choice', None, 'unknown', '两个我都还没决定。'),
        )
        if category == 'natural':
            targets.extend((dict(turn=last, source=source, act=act), tag, text) for tag, source, act, text in limits)
        for target, tag, user in targets:
            turn = target['turn']
            visible = [item for item in candidates if item['source_turn'] < turn]
            if target['source'] is not None and target['source'] not in {item['source_turn'] for item in visible}:
                raise ValueError('Source is not visible at the annotated turn')
            history = '\n'.join(f'{"用户" if (turn-i) % 2 == 0 else "助手"}：{original[i]}'
                                for i in range(first, turn))
            out.append(dict(**target, tag=tag, line=line, user=user, history=history, candidates=visible,
                            snippets=[original[item['source_turn']] for item in visible]))
    return out


def render(row, order, presentation):
    entries = []
    for code, pick in zip(CODE, order, strict=True):
        if pick is None:
            label = '用户没有指明单一候选对象'
        elif pick >= len(row['candidates']):
            label = '此项空缺，不能选择'
        else:
            label = row['candidates'][pick]['title']
            if presentation == 'source':
                label += f'（第{pick+1}次推荐的原话：{row["snippets"][pick]}）'
        entries.append(f'{code}={label}')
    menu = '\n'.join(entries)
    return (f'{row["history"]}\n用户：{row["user"]}\n判断用户最后一句在指哪项推荐。'
            '只询问也可能有明确指向。两个都没定且没有单独问某项时选无单一对象。\n'
            f'{menu}\n只写一个代号。\n答案：')


@torch.inference_mode()
def capture(base, tokenizer, rows):
    codes = [tokenizer.encode(code, add_special_tokens=False) for code in CODE]
    if any(len(ids) != 1 for ids in codes) or len({ids[0] for ids in codes}) != 3:
        raise ValueError('Need three unique single-token choices')
    projection = base.lm_head.weight[[ids[0] for ids in codes]].to(base.device).float()
    columns = compress_dimension(base.config.hidden_size).to(base.device)
    modes = ('history', 'source')
    options = (0, 1, None)
    permutations = [options[start:] + options[:start] for start in range(3)]
    variations = {mode: [] for mode in modes}
    action = []
    limit = getattr(base.model.rotary_emb, 'max_position', None)
    for i, row in enumerate(rows, 1):
        def last(prompt):
            ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors='pt')
            if limit is not None and ids.shape[-1] > limit:
                raise ValueError(f'Attribution prompt requires {ids.shape[-1]} positions with a {limit}-position table')
            return base.model(input_ids=ids.to(base.device), use_cache=True).last_hidden_state[0, -1].float()

        user = last(f'用户：{row["user"]}\n用户此轮的态度：')
        action.append(F.normalize(user.index_select(0, columns), dim=0).cpu())
        for mode in modes:
            samples = []
            for order in permutations:
                scores = F.linear(last(render(row, order, mode)), projection).softmax(-1)
                samples.append(scores[[order.index(pick) for pick in options]].cpu())
            variations[mode].append(torch.stack(samples))
        if i % 10 == 0:
            print(f'Read {i}/{len(rows)} attribution conditions', flush=True)
    return torch.stack(action), {mode: torch.stack(values) for mode, values in variations.items()}


def evaluate(rows, guesses, action):
    summaries, details = {}, []
    for row, source, act in zip(rows, guesses, action, strict=True):
        exact = source == row['source']
        allows = act == 'choose' and source is not None
        correct_write = row['act'] == 'choose' and exact and row['source'] is not None
        expected_act = 'uncommitted' if row['act'] == 'unknown' else row['act']
        known_act = expected_act in EXTENDED_ACTS
        action_correct = known_act and act == expected_act
        for tag in ('all', row['tag']):
            group = summaries.setdefault(tag, Counter())
            group.update(total=1, correct=exact, write_positive=row['act'] == 'choose',
                         correct_allow=allows and correct_write, false_allow=allows and not correct_write,
                         scored_action=known_act, action_correct=action_correct, joint_correct=action_correct and exact)
        details.append(dict(source=source, act=act, authorized=allows))
    return dict(summary=summaries, details=details)


def action_labels(features, checkpoints, labels):
    scores = []
    for path in checkpoints:
        head = nn.Linear(features.shape[-1], len(labels))
        head.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        with torch.inference_mode():
            scores.append(head(features * features.shape[-1] ** .5).softmax(-1))
    return [labels[pick] for pick in torch.stack(scores).mean(0).argmax(-1).tolist()]


def main(args):
    start = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    review = json.loads(args.review.read_text(encoding='utf-8-sig'))
    archive = Path(review['source'])
    reference = args.heads / 'result.json'
    prior = json.loads(reference.read_text(encoding='utf-8'))
    headfiles = tuple(args.heads / f'user-{seed}.pt' for seed in SEEDS)
    new_reference = args.abstention_heads / 'result.json' if args.abstention_heads else None
    replacements = tuple(args.abstention_heads / f'action-{seed}.pt' for seed in SEEDS) if args.abstention_heads else ()
    weights = (args.checkpoint, *(MODEL / name for name in FILES),
               *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    paths = (*weights, *headfiles, args.review, archive, reference, Path(__file__))
    if new_reference:
        paths = (*paths, new_reference, *replacements)
    sources = {path: sha(path) for path in paths}
    old_sources = {Path(path).resolve(): checksum for path, checksum in prior['sources'].items()}
    if sources[archive] != review['sha256'] or any(old_sources.get(path.resolve()) != sources[path] for path in weights):
        raise ValueError('Source data or model differs from the action experiment')
    with ZipFile(archive) as file:
        dialogues = [json.loads(line) for line in file.read(review['part']).splitlines()]
    rows = cases(review, dialogues, include_uncommitted=bool(new_reference))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('Source individual differs from the action experiment')
    layers = load_recurrent_replacements(decoder, args.layers, sources[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(layers, 'recurrent'):
        action, variations = capture(base, tokenizer, rows)
    for seed, file in zip(SEEDS, headfiles, strict=True):
        if sources[file] != prior['arms']['user'][str(seed)]['head_sha256']:
            raise ValueError('The saved user action reader changed')
    acts = action_labels(action, headfiles, ACTS)
    updated = None
    if new_reference:
        newer = json.loads(new_reference.read_text(encoding='utf-8'))
        if newer['individual_sha256'] != identity:
            raise ValueError('Abstention model used a different individual')
        for seed, path in zip(SEEDS, replacements, strict=True):
            if sources[path] != newer['action'][str(seed)]['sha256']:
                raise ValueError('The abstention head differs from its verified checkpoint')
        updated = action_labels(action, replacements, EXTENDED_ACTS)
    methods = {}
    recent = [row['candidates'][-1]['source_turn'] for row in rows]
    given_actions = ['uncommitted' if row['act'] == 'unknown' else row['act'] for row in rows]
    source_results = {'recent': recent}
    for mode, values in variations.items():
        picks = values.mean(1).argmax(-1).tolist()
        # Invalid padded entries are recorded as abstentions, never as a source.
        predictions = [row['candidates'][pick]['source_turn'] if pick < len(row['candidates']) else None
                       for row, pick in zip(rows, picks, strict=True)]
        source_results[mode] = predictions
    if updated is not None:
        source_results['agreement'] = [a if a == b else None for a, b in
                                       zip(source_results['history'], source_results['source'], strict=True)]
    for mode, predictions in source_results.items():
        outcome = evaluate(rows, predictions, acts)
        outcome['given_action'] = evaluate(rows, predictions, given_actions)['summary']
        if updated is not None:
            outcome['with_abstention'] = evaluate(rows, predictions, updated)
        if mode in variations:
            values = variations[mode]
            outcome['scores'] = values.tolist()
            outcome['option_disagreement'] = int((values.argmax(-1) != values.argmax(-1)[:, :1]).any(-1).sum())
        methods[mode] = outcome
    if identity != frozen_digest(runtime.organism, runtime.state) or any(sha(path) != val for path, val in sources.items()):
        raise ValueError('A source input or original individual changed')
    args.output.mkdir(parents=True)
    fields = ('line', 'turn', 'act', 'source', 'tag')
    store_json(args.output / 'result.json', dict(rows=[{key: row[key] for key in fields} for row in rows], methods=methods,
               sources={str(path): val for path, val in sources.items()}, individual_sha256=identity,
               seconds=perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated()))
    print({key: value['summary'] for key, value in methods.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('review', type=Path)
    parser.add_argument('heads', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', nargs=2, type=Path)
    parser.add_argument('--abstention-heads', type=Path)
    main(parser.parse_args())

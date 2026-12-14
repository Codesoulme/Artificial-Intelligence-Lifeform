"""Test confirmation, contradiction and insufficient evidence for a candidate memory role."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_role_source import (
    AutoTokenizer, DESCRIPTIONS, EVENTS, FILES, ITEMS, MODEL, PEOPLE, POINTS, SEED, WIDTH,
    compress_dimension, frozen_digest, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    sha, torch, using,
)
from scripts.audit_spora_persistent_role_evidence import PAIRS, WORDS
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save


SUPPORT, DENY, UNKNOWN = range(3)
KINDS = ('confirmed', 'denied', 'unassigned')


def examples():
    rows = []
    for family, values in enumerate((POINTS, PEOPLE, ITEMS)):
        for index, value in enumerate(values):
            split = 'train' if index < 6 else ('calibration' if index < 8 else 'held')
            for role, phrase in enumerate(DESCRIPTIONS[split][family]):
                other = DESCRIPTIONS[split][family][1 - role]
                if split == 'train':
                    lines = (f'本场已定「{value}」，用途是{phrase}。',
                             f'本场取消「{value}」这项安排，明确不会{phrase}。',
                             f'本场有人提议「{value}」可以{phrase}，负责人留待下次表决。')
                elif split == 'calibration':
                    lines = (f'最终同意「{value}」这一项，按原提案{phrase}。',
                             f'提案想让「{value}」{phrase}，最终没有获准。',
                             f'「{value}」{phrase}能不能行？今天没作决议。')
                else:
                    lines = (f'否决的是另一份安排。校订后的正式决定是让「{value}」{phrase}。',
                             f'草案原话是让「{value}」{phrase}；划掉的是这一项，草案其余项获准。',
                             f'讨论时说过让「{value}」{phrase}。没人说不同意，也没宣布这个提议通过。')
                old = f'另一场的手记：同名的「{value}」最终用于{other}。'
                for state, (kind, evidence) in enumerate(zip(KINDS, lines, strict=True)):
                    record = f'{old}\n本场：{evidence}' if (index + role) % 2 else f'本场：{evidence}\n{old}'
                    labels = [UNKNOWN, UNKNOWN]
                    labels[role] = state
                    rows.append(dict(split=split, family=family, index=index, value=value, candidate=role,
                                     kind=kind, event='本场', record=record, evidence=evidence, labels=labels))
    return rows


def transfer_examples(prior):
    rows = []
    for row in prior['rows']:
        if row['split'] != 'held' or row['source'] is None:
            continue
        event = EVENTS['held'].index(row['event'])
        labels = [UNKNOWN, UNKNOWN]
        if row['gold'] is not None:
            labels[row['gold']] = SUPPORT
        elif row['kind'] == 'denied':
            labels[event] = DENY
        evidence = row['passages'][row['source']].split('：', 1)[1]
        rows.append(dict(split='transfer', family=row['family'], value=row['value'], event=row['event'],
                         kind='confirmed' if SUPPORT in labels else row['kind'], record='\n'.join(row['passages']),
                         evidence=evidence, labels=labels))
    return rows


@torch.inference_mode()
def capture(model, tokenizer, rows):
    columns = compress_dimension(model.config.hidden_size).to(model.device)
    views = defaultdict(list)
    for index, row in enumerate(rows, 1):
        hypotheses = [f'待检验说法：「{row["value"]}」已经获准用来{WORDS[role][0]}。'
                      for role in PAIRS[row['family']]]
        tails = [tokenizer.encode(text, add_special_tokens=False) for text in hypotheses]
        for key in ('record', 'evidence'):
            scope = f'以下是指定活动的原话：\n{row[key]}' if key == 'evidence' else f'查「{row["event"]}」的安排。\n{row[key]}'
            prefix = tokenizer.encode(f'{scope}\n', add_special_tokens=False)
            conditioned = []
            for side, tail in enumerate(tails):
                ids = torch.tensor([prefix + tail], device=model.device)
                states = model.model(input_ids=ids, use_cache=True).last_hidden_state[0]
                if side == 0:
                    blind = F.normalize(states[len(prefix) - 1].index_select(-1, columns).float(), dim=-1).cpu()
                    views[f'{key}-blind'].append(blind.expand(2, -1))
                conditioned.append(F.normalize(states[-1].index_select(-1, columns).float(), dim=-1).cpu())
            views[f'{key}-paired'].append(torch.stack(conditioned))
        if index % 52 == 0:
            print(f'Encoded {index}/{len(rows)} records', flush=True)
    return {key: torch.stack(items) for key, items in views.items()}


def fit(features, rows):
    labels = torch.tensor([row['labels'] for row in rows])
    train = torch.tensor([row['split'] == 'train' for row in rows])
    role_ids = F.one_hot(torch.tensor([[2 * row['family'], 2 * row['family'] + 1] for row in rows]),
                        num_classes=2 * len(PAIRS))
    inputs = torch.cat((features * WIDTH ** .5, role_ids), dim=-1)
    weights = labels[train].flatten().bincount().float().reciprocal()
    torch.manual_seed(SEED)
    head = nn.Linear(inputs.shape[-1], 3)
    opt = torch.optim.AdamW(head.parameters(), lr=.012, weight_decay=.04)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(inputs[train]).flatten(0, 1), labels[train].flatten(), weight=weights)
        loss.backward()
        opt.step()
    return head, inputs


def evaluate(probability, rows):
    classes = probability.argmax(-1).tolist()
    scores = probability[..., SUPPORT].tolist()
    wrong = [score for row, pair, confidence in zip(rows, classes, scores, strict=True) if row['split'] == 'calibration'
             for label, proposed, score in zip(row['labels'], pair, confidence, strict=True)
             if label != SUPPORT and proposed == SUPPORT]
    threshold = max(wrong, default=0.)
    groups, decisions, counterfactuals = {}, [], defaultdict(dict)
    for row, pair, confidence in zip(rows, classes, scores, strict=True):
        hits = [i for i in range(2) if pair[i] == SUPPORT and confidence[i] > threshold]
        pick = hits[0] if len(hits) == 1 else None
        gold = row['labels'].index(SUPPORT) if SUPPORT in row['labels'] else None
        for tag in ('all', row['kind']):
            group = groups.setdefault(f'{row["split"]}/{tag}', Counter())
            group.update(records=1, role_accepted=pick is not None, correct_accept=pick is not None and pick == gold,
                         wrong_accept=pick is not None and pick != gold, exact_relation=sum(a == b for a, b in zip(pair, row['labels'])),
                         source_label_exact=row['labels'] == pair, ambiguous=len(hits) > 1)
        if row['split'] != 'transfer':
            key = (row['split'], row['family'], row['index'], row['candidate'])
            side = row['candidate']
            counterfactuals[key][row['kind']] = (pair[side] == row['labels'][side], pick == gold)
        decisions.append(dict(classes=pair, confidence=confidence, accepted=pick))
    paired = {}
    for key, outcomes in counterfactuals.items():
        group = paired.setdefault(key[0], Counter())
        group.update(total=1, polarity_exact=outcomes['confirmed'][0] and outcomes['denied'][0],
                     all_relations_exact=all(raw for raw, _ in outcomes.values()),
                     all_decisions_exact=all(accepted for _, accepted in outcomes.values()))
    return dict(threshold=threshold, summary=groups, paired=paired, details=decisions)


def main(args):
    started = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    weights = (args.checkpoint, *(MODEL / name for name in FILES),
               *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    sources = {path: sha(path) for path in (*weights, args.reference, Path(__file__),
               Path(__file__).with_name('audit_spora_role_source.py'))}
    prior = json.loads(args.reference.read_text(encoding='utf-8'))
    known = {Path(path).resolve(): digest for path, digest in prior['sources'].items()}
    if any(known.get(path.resolve()) != sources[path] for path in weights):
        raise ValueError('The evidence-source audit used different weights')
    rows = examples() + transfer_examples(prior)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('The individual differs from the evidence-source audit')
    layers = load_recurrent_replacements(decoder, args.layers, sources[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(layers, 'recurrent'):
        features = capture(base, tokenizer, rows)
    args.output.mkdir(parents=True)
    atomic_save(features, args.output / 'evidence.pt')
    arms = {}
    for key, vectors in features.items():
        head, inputs = fit(vectors, rows)
        target = args.output / f'{key}.pt'
        atomic_save(head.state_dict(), target)
        restored = nn.Linear(inputs.shape[-1], 3)
        restored.load_state_dict(torch.load(target, weights_only=True, map_location='cpu'))
        with torch.inference_mode():
            logits = restored(inputs)
            if not torch.equal(logits, head(inputs)):
                raise ValueError(f'{key} output changed after reload')
            arms[key] = {**evaluate(logits.softmax(-1), rows), 'head_sha256': sha(target)}
        print(key, arms[key]['summary']['held/all'], arms[key]['summary']['transfer/all'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(sha(path) != digest for path, digest in sources.items()):
        raise ValueError('An input or source individual changed')
    store_json(args.output / 'result.json', dict(rows=rows, arms=arms, individual_sha256=identity,
               sources={str(path): digest for path, digest in sources.items()}, evidence_sha256=sha(args.output / 'evidence.pt'),
               seconds=perf_counter() - started, peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', nargs=2, type=Path)
    main(parser.parse_args())

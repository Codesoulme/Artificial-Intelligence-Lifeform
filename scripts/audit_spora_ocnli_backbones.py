"""Compare parent and two-layer SPORA on Chinese negation and inference."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from time import perf_counter

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_fast_weight_lexical_write import compress_dimension
from scripts.benchmark_spora_recurrent_dialogue import (
    MODEL, AutoTokenizer, frozen_digest, load_full_streamed, load_integrated_runtime, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_recurrent_decode import load_recurrent_replacements


LABELS = ('entailment', 'contradiction', 'neutral')
GENRES = ('phone', 'tv')
NEGATION = re.compile('没有|不是|不会|不要|不能|没法|未曾|并非|不愿|不想')
CLAUSES = re.compile(r'[^，。！？；,.!?;]+[，。！？；,.!?;]?')
SEEDS = (17461, 17462, 17463)


def read_dataset(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def text_key(row):
    return ''.join(row['sentence1'].split())


def selection(train, dev):
    valid = lambda row: row['genre'] in GENRES and row['label'] in LABELS
    dev_ids = {row['prem_id'] for row in dev}
    dev_text = {text_key(row) for row in dev}
    train = [row for row in train if valid(row) and row['prem_id'] not in dev_ids and text_key(row) not in dev_text]
    dev = [row for row in dev if valid(row)]
    selected = []
    for split, pool in (('train', train), ('dev', dev)):
        for label in LABELS:
            for negate in (False, True):
                bucket = [row for row in pool if row['label'] == label and bool(NEGATION.search(row['sentence1'])) == negate]
                bucket.sort(key=lambda row: sha256(f'spora-ocnli-v1/{split}/{row["id"]}'.encode()).hexdigest())
                keep = 30 if split == 'train' else (len(bucket) if negate else 16)
                if len(bucket) < keep:
                    raise ValueError(f'Insufficient rows for {split}/{label}/{negate}')
                for row in bucket[:keep]:
                    selected.append({**row, 'split': split, 'negation_cue': negate})
    return selected


def make_views(row):
    premise = row['sentence1']
    evidence = ''.join(match.group() for match in CLAUSES.finditer(premise) if NEGATION.search(match.group()))
    evidence = evidence or premise
    claim = f'\n假设：{row["sentence2"]}\n关系：'
    return {'whole': f'原句：{premise}{claim}', 'local': f'原句：{evidence}{claim}', 'claim_only': claim.lstrip()}


@torch.inference_mode()
def capture(base, tokenizer, rows, layout):
    columns = compress_dimension(base.config.hidden_size).to(base.device)
    vectors = defaultdict(list)
    for count, row in enumerate(rows, 1):
        cached = {}
        for name, view in make_views(row).items():
            if view not in cached:
                tokens = tokenizer.encode(view, add_special_tokens=False, return_tensors='pt').to(base.device)
                states = base.model(input_ids=tokens, use_cache=True).last_hidden_state[0, -1]
                cached[view] = F.normalize(states.index_select(0, columns).float(), dim=-1).cpu()
            vectors[name].append(cached[view])
        if count % 60 == 0:
            print(f'{layout} {count}/{len(rows)}', flush=True)
    return {name: torch.stack(items) for name, items in vectors.items()}


def fit(features, labels, train, seed):
    width = features.shape[-1]
    torch.manual_seed(seed)
    head = nn.Linear(width, len(LABELS))
    opt = torch.optim.AdamW(head.parameters(), lr=.012, weight_decay=.04)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        scores = head(features[train] * width ** .5)
        loss = F.cross_entropy(scores, labels[train])
        loss.backward()
        opt.step()
    return head


def score(rows, labels, guesses):
    counts, premises = {}, defaultdict(list)
    for row, label, guess in zip(rows, labels, guesses, strict=True):
        region = 'negation' if row['negation_cue'] else 'control'
        for tag in ('all', region):
            cell = counts.setdefault(f'{row["split"]}/{tag}', Counter())
            cell.update(total=1, correct=label == guess, contradicted=label == 1, false_approval=label == 1 and guess == 0)
        if row['split'] == 'dev' and row['negation_cue']:
            premises[row['prem_id']].append((label, guess))
    multi = [items for items in premises.values() if len({label for label, _ in items}) > 1]
    return dict(summary=counts, multi_label_premises=len(multi), multi_label_all_correct=sum(
        all(label == guess for label, guess in items) for items in multi))


def bootstrap(rows, labels, parent, recurrent):
    groups = defaultdict(list)
    for row, label, old, new in zip(rows, labels, parent, recurrent, strict=True):
        if row['split'] == 'dev' and row['negation_cue']:
            groups[row['prem_id']].append((new == label) - (old == label))
    blocks = [(sum(items), len(items)) for items in groups.values()]
    rng = random.Random(20261128)
    estimates = []
    for _ in range(2000):
        draw = rng.choices(blocks, k=len(blocks))
        estimates.append(sum(total for total, _ in draw) / sum(size for _, size in draw))
    estimates.sort()
    return [estimates[50], estimates[1949]]


def compare(rows, features, output):
    targets = torch.tensor([LABELS.index(row['label']) for row in rows])
    train = torch.tensor([row['split'] == 'train' for row in rows])
    results = {}
    for seed in SEEDS:
        results[str(seed)] = {}
        for view, parent_features in features['parent'].items():
            vectors = {'parent': parent_features, 'recurrent': features['recurrent'][view]}
            heads = {layout: fit(matrix, targets, train, seed) for layout, matrix in vectors.items()}
            outcomes, guesses = {}, {}
            for layout, head in heads.items():
                path = output / f'{seed}-{view}-{layout}.pt'
                atomic_save(head.state_dict(), path)
                restored = nn.Linear(parent_features.shape[-1], len(LABELS))
                restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
                for inference, matrix in vectors.items():
                    name = f'{layout}_on_{inference}'
                    with torch.inference_mode():
                        inputs = matrix * matrix.shape[-1] ** .5
                        logits = restored(inputs)
                        if not torch.equal(logits, head(inputs)):
                            raise ValueError('Reload changed logits')
                        predictions = logits.argmax(-1).tolist()
                    guesses[name] = predictions
                    outcomes[name] = {**score(rows, targets.tolist(), predictions), 'head_sha256': sha(path), 'predicted': predictions}
            outcomes['matched_negation_delta_interval'] = bootstrap(rows, targets.tolist(), guesses['parent_on_parent'],
                                                                   guesses['recurrent_on_recurrent'])
            results[str(seed)][view] = outcomes
    return results


def main(args):
    started = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    dataset = args.source / 'train.3k.json', args.source / 'dev.json'
    manifest = args.source / 'source.json'
    weights = (args.checkpoint, *(MODEL / name for name in FILES),
               *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    sources = {path: sha(path) for path in (*weights, *dataset, manifest, args.reference, Path(__file__))}
    origin = json.loads(manifest.read_text(encoding='utf-8-sig'))
    if any(origin['files'][path.name]['sha256'] != sources[path] for path in dataset):
        raise ValueError('Dataset digest mismatch')
    prior = json.loads(args.reference.read_text(encoding='utf-8'))
    known = {Path(path).resolve(): digest for path, digest in prior['sources'].items()}
    if any(known.get(path.resolve()) != sources[path] for path in weights):
        raise ValueError('Checkpoint changed since the previous audit')
    rows = selection(*(read_dataset(path) for path in dataset))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('The individual changed since the previous audit')
    layers = load_recurrent_replacements(decoder, args.layers, sources[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    features = {}
    for layout in ('parent', 'recurrent'):
        with using(layers, layout):
            features[layout] = capture(base, tokenizer, rows, layout)
    args.output.mkdir(parents=True)
    vectors = args.output / 'features.pt'
    atomic_save(features, vectors)
    results = compare(rows, features, args.output)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(sha(path) != digest for path, digest in sources.items()):
        raise ValueError('A source or original individual changed')
    fields = ('id', 'prem_id', 'label', 'genre', 'split', 'negation_cue')
    selected = [{key: row[key] for key in fields} for row in rows]
    store_json(args.output / 'result.json', dict(rows=selected, arms=results, source_commit=origin['commit'],
               individual_sha256=identity, sources={str(path): digest for path, digest in sources.items()},
               features_sha256=sha(vectors), fragment_shortened=sum(make_views(row)['whole'] != make_views(row)['local']
                   and len(make_views(row)['whole']) > len(make_views(row)['local']) for row in rows if row['split'] == 'dev'),
               seconds=perf_counter()-started, peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', nargs=2, type=Path)
    main(parser.parse_args())

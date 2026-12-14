"""Read selection, rejection and inquiry in unchanged Chinese recommendation turns."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from scripts.audit_spora_ocnli_backbones import (
    FILES, MODEL, SEEDS, AutoTokenizer, compress_dimension, fit, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from torch.nn import functional as F


ACTS = ('choose', 'reject', 'ask')
# Original Chinese file line (one based), utterance index (zero based).
MARKS = {
    'train': (
        ((306, 10), (341, 10), (380, 12), (386, 15), (424, 10), (429, 10), (475, 8), (483, 10), (550, 6), (558, 8), (559, 10)),
        ((3, 4), (16, 5), (19, 13), (38, 11), (71, 13), (76, 5), (84, 4), (85, 5), (105, 4), (117, 4), (129, 11)),
        ((1, 10), (6, 8), (20, 4), (24, 8), (31, 8), (33, 8), (45, 4), (49, 15), (55, 8), (75, 8), (80, 8)),
    ),
    'dev': (
        ((2, 10), (200, 10), (221, 17), (428, 10), (146, 15), (656, 8), (41, 10), (130, 12), (399, 10), (415, 10), (531, 17), (564, 10)),
        ((6, 11), (17, 4), (24, 4), (64, 11), (67, 13), (75, 13), (79, 11), (94, 13), (105, 5), (131, 13), (145, 13), (178, 4)),
        ((5, 8), (9, 8), (19, 8), (23, 8), (25, 8), (31, 8), (59, 8), (120, 8), (91, 8), (97, 10), (106, 8), (118, 8)),
    ),
}
CHOOSE_CUES = re.compile(r'去看|去听|要听|要看|想去|就听|就去|去尝|听一听|想听|得去|要去')
REJECT_CUES = re.compile(r'不感兴趣|不想|不太想|换一个|有别的|没有兴趣|没兴趣')


def utterance(text):
    # Dataset formatting uses spaces between words and [n] for task transitions.
    return re.sub(r'^\[\d+\]', '', ''.join(text.split()))


def examples(archive):
    rows, seen = [], {}
    for split, groups in MARKS.items():
        if len({line for group in groups for line, _ in group}) != sum(map(len, groups)):
            raise ValueError('A dialogue occurs in multiple annotations in this split')
        with archive.open(f'data/zh_{split}.txt') as source:
            records = [json.loads(line) for line in source]
        for act, marks in zip(ACTS, groups, strict=True):
            for line, turn in marks:
                items = records[line - 1]['conversation']
                if not 3 <= turn < len(items):
                    raise ValueError('Annotation does not point at a valid utterance')
                user = utterance(items[turn])
                key = re.sub(r'[^\w]', '', user)
                if key in seen and seen[key] != split:
                    raise ValueError(f'Duplicate user text across splits: {split}/{line}/{turn}')
                seen[key] = split
                # The immediately preceding roles were reviewed in their original contexts.
                segment = [utterance(item) for item in items[turn - 3:turn + 1]]
                previous = '\n'.join(f'{speaker}：{sentence}' for speaker, sentence in
                                     zip(('助手', '用户', '助手'), segment[:-1], strict=True))
                rows.append(dict(split=split, line=line, turn=turn, act=act, user=user, preceding=previous))
    return rows


def lexical(user):
    if REJECT_CUES.search(user):
        return 'reject'
    if CHOOSE_CUES.search(user):
        return 'choose'
    return 'ask'


@torch.inference_mode()
def capture(base, tokenizer, rows):
    columns = compress_dimension(base.config.hidden_size).to(base.device)
    features = {'user': [], 'recent': []}
    for i, row in enumerate(rows, 1):
        end = f'用户：{row["user"]}\n用户此轮的态度：'
        for name, text in (('user', end), ('recent', f'{row["preceding"]}\n{end}')):
            tokens = tokenizer.encode(text, return_tensors='pt', add_special_tokens=False).to(base.device)
            state = base.model(input_ids=tokens, use_cache=True).last_hidden_state[0, -1]
            features[name].append(F.normalize(state.index_select(0, columns).float(), dim=-1).cpu())
        if i % 23 == 0:
            print(f'Read {i}/{len(rows)} unchanged utterances', flush=True)
    return {name: torch.stack(vectors) for name, vectors in features.items()}


def score(rows, guesses):
    summary, mistakes = {}, []
    for row, guess in zip(rows, guesses, strict=True):
        for group in ('all', row['act']):
            counts = summary.setdefault(f'{row["split"]}/{group}', Counter())
            counts.update(total=1, correct=guess == row['act'], false_choose=guess == 'choose' and row['act'] != 'choose')
        if guess != row['act']:
            mistakes.append((row['split'], row['line'], row['turn'], row['act'], guess))
    return dict(summary=summary, mistakes=mistakes, predicted=guesses)


def main(args):
    start = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    weights = (args.checkpoint, *(MODEL / name for name in FILES),
               *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    inputs = (*weights, args.archive, args.reference, Path(__file__))
    digests = {path: sha(path) for path in inputs}
    if digests[args.archive] != '14f1823f31d360cba6d3b72f1676cbe9e2bb449dfcebceefdc36fdccea2e6dba':
        raise ValueError('Need the pinned DuRecDial 2.0 archive')
    prior = json.loads(args.reference.read_text(encoding='utf-8'))
    known = {Path(path).resolve(): digest for path, digest in prior['sources'].items()}
    if any(known.get(path.resolve()) != digests[path] for path in weights):
        raise ValueError('Model source changed since the last confirmation audit')
    with ZipFile(args.archive) as archive:
        rows = examples(archive)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('Source individual differs from the previous confirmation audit')
    layers = load_recurrent_replacements(decoder, args.layers, digests[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(layers, 'recurrent'):
        features = capture(base, tokenizer, rows)
    args.output.mkdir(parents=True)
    atomic_save(features, args.output / 'features.pt')
    target = torch.tensor([ACTS.index(row['act']) for row in rows])
    mask = torch.tensor([row['split'] == 'train' for row in rows])
    arms = {}
    for name, vectors in features.items():
        arms[name] = {}
        inputs = vectors * vectors.shape[-1] ** .5
        for seed in SEEDS:
            head = fit(vectors, target, mask, seed)
            path = args.output / f'{name}-{seed}.pt'
            atomic_save(head.state_dict(), path)
            before = head(inputs).detach()
            head.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
            with torch.inference_mode():
                after = head(inputs)
            if not torch.equal(before, after):
                raise ValueError('Saved action head changed predictions')
            result = score(rows, [ACTS[decision] for decision in after.argmax(-1).tolist()])
            arms[name][str(seed)] = {**result, 'head_sha256': sha(path)}
            print(name, seed, result['summary']['dev/all'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(sha(path) != digest for path, digest in digests.items()):
        raise ValueError('A source or original individual changed')
    fields = ('split', 'line', 'turn', 'act')
    store_json(args.output / 'result.json', dict(rows=[{k: row[k] for k in fields} for row in rows], arms=arms,
               lexical=score(rows, [lexical(row['user']) for row in rows]), individual_sha256=identity,
               sources={str(path): digest for path, digest in digests.items()}, evidence_sha256=sha(args.output / 'features.pt'),
               seconds=perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', nargs=2, type=Path)
    main(parser.parse_args())

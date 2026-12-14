"""Intervene on candidate names while retaining the original clause-to-source bindings."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from scripts.audit_spora_clause_bound_actions import (
    TRAIN_HASH, FILES, MODEL, SEEDS, AutoTokenizer, action_examples, adapt, capture,
    evaluate, examples, frozen_digest, load_full_streamed, load_integrated_runtime,
    load_recurrent_replacements, predict, sha, torch, training_examples, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.research_clause_actions import clauses, compact_name, substitute_names


PLACEHOLDER = '某处'
NEW_NAMES = ('云浦宾馆', '南桥客栈')


def mask_action(row, clause):
    return substitute_names(clause, {candidate['title']: PLACEHOLDER for candidate in row['candidates']})


def rename(row, names, name):
    replacements = dict(zip((item['title'] for item in row['candidates']), names, strict=True))
    return {**row, 'variant': name, 'user': substitute_names(row['user'], replacements),
            'candidates': [{**item, 'title': replacements[item['title']]} for item in row['candidates']]}


def interventions(rows):
    paired = []
    for row in rows:
        if row['tag'] != 'mixed':
            continue
        a, b = [item['title'] for item in row['candidates']]
        pair = [{**row, 'variant': 'original'}, rename(row, (b, a), 'swap'), rename(row, NEW_NAMES, 'new')]
        views = [mask_action(item, item['user']) for item in pair]
        if len(set(views)) != 1 or any([v['source_turn'] for v in item['candidates']] !=
                                      [v['source_turn'] for v in row['candidates']] for item in pair):
            raise ValueError('The intervention changed more than the candidate names')
        paired.append(pair)
    return paired


def name_inventory(dialogues):
    return {value: PLACEHOLDER for dialogue in dialogues.values() for message in dialogue['messages']
            if message['role'] == 'sys' for kind, _, slot, value in message['dialog_act']
            if kind in ('Inform', 'Recommend') and slot == '名称' and isinstance(value, str)
            and len(value) >= 3 and value in message['content']}


def span_examples(path):
    review = json.loads(path.read_text(encoding='utf-8-sig'))
    sources = {split: Path(values['path']) for split, values in review['sources'].items()}
    corpora = {}
    for split, source in sources.items():
        if sha(source) != review['sources'][split]['sha256']:
            raise ValueError('The span review source changed')
        with ZipFile(source) as archive:
            corpora[split] = json.loads(archive.read(f'{split}.json'))
    segments, covered, multiple = [], 0, 0
    for row in review['rows']:
        raw = corpora[row['part']][row['dialogue']]['messages'][row['turn']]
        if raw['role'] != 'usr':
            raise ValueError('Expected a user utterance')
        raw = raw['content']
        spans = row['spans']
        if any(not 0 <= item['start'] < item['end'] <= len(raw) for item in spans):
            raise ValueError('Invalid reviewed span')
        counts = Counter()
        for item in spans:
            candidates = [index for index, (start,end,_) in enumerate(clauses(raw))
                          if start <= item['start'] < item['end'] <= end]
            covered += bool(candidates)
            counts.update(candidates)
        multiple += sum(count > 1 for count in counts.values())
        segments.append(dict(part=row['part'], line=row['dialogue'], turn=row['turn'], total=len(spans),
                             literal_coverage=sum(counts.values()), shared_clauses=sum(count > 1 for count in counts.values())))
    return dict(rows=segments, covered=covered, multiple_in_one_clause=multiple)


def name_effect(pairs, probabilities, transform):
    groups = []
    for index, variants in enumerate(pairs):
        individual = []
        for row in variants:
            decisions = [predict(transform(row, part), probabilities) for _, _, part in clauses(row['user'])]
            individual.append(dict(variant=row['variant'], acts=decisions))
        groups.append(dict(group=index, original_context=row['line'], invariant=len({tuple(x['acts']) for x in individual}) == 1,
                           readings=individual))
    return dict(groups=groups, invariant=sum(item['invariant'] for item in groups))


def main(args):
    start = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    review = json.loads(args.review.read_text(encoding='utf-8-sig'))
    archive = Path(review['source'])
    previous = args.heads / 'result.json'
    reference = json.loads(previous.read_text(encoding='utf-8'))
    heads = [args.heads / f'action-{seed}.pt' for seed in SEEDS]
    weights = (args.checkpoint, *(MODEL / name for name in FILES),
               *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    files = (*weights, *heads, args.review, archive, args.train, args.durec, args.spans, previous, Path(__file__),
             Path(__file__).with_name('audit_spora_clause_bound_actions.py'),
             Path(__file__).parents[1] / 'spora/research_clause_actions.py')
    digests = {path: sha(path) for path in files}
    known = {Path(path).resolve(): digest for path, digest in reference['sources'].items()}
    if (digests[archive] != review['source_sha256'] or digests[args.train] != TRAIN_HASH
            or any(known.get(path.resolve()) != digests[path] for path in (*weights, args.durec))):
        raise ValueError('Model or corpus differs from the audited sources')
    if any(digests[path] != reference['heads'][path.name] for path in heads):
        raise ValueError('Previously saved clause head changed')
    with ZipFile(archive) as file:
        rows = examples(review, json.loads(file.read(review['member'])))
    pairs = interventions(rows)
    held = [*rows, *(variant for pair in pairs for variant in pair[1:])]
    with ZipFile(args.train) as file:
        dialogues = json.loads(file.read('train.json'))
        extra = training_examples(dialogues)
    with ZipFile(args.durec) as file:
        natural = action_examples(file)
    names = name_inventory(dialogues)
    training = [(row['user'], row['act']) for row in natural if row['split'] == 'train'] + extra
    excluded = {compact_name(text) for row in held for _,_,part in clauses(row['user'])
                for text in (part, mask_action(row, part))}
    augmented = list(dict.fromkeys((text, action) for original,action in training
                                  for text in (original, substitute_names(original, names)) if compact_name(text) not in excluded))
    checks = [(row['user'], row['act']) for row in natural if row['split'] in ('dev', 'contrast')]
    texts = list(dict.fromkeys([text for text,_ in (*augmented,*checks)] + [text for row in held
                            for _,_,part in clauses(row['user']) for text in (part, mask_action(row, part))]))
    boundaries = span_examples(args.spans)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != reference['individual_sha256']:
        raise ValueError('Unexpected individual')
    layers = load_recurrent_replacements(decoder, args.layers, digests[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(layers,'recurrent'):
        observations = capture(model, tokenizer, texts)
    args.output.mkdir(parents=True)
    saved, fixed, tuned = {}, [], []
    for seed,path in zip(SEEDS, heads, strict=True):
        target = args.output / f'action-{seed}.pt'
        previous, updated = adapt(path, augmented, observations, seed, target)
        fixed.append(previous)
        tuned.append(updated)
        saved[target.name] = sha(target)
    results = {}
    for label,probability in (('unchanged', fixed), ('augmented', tuned)):
        for view,transform in (('raw', None), ('masked', mask_action)):
            name = f'{label}-{view}'
            outcomes = evaluate(rows, probability, segmented=True, action_view=transform)
            results[name] = {**outcomes, 'name_effect': name_effect(pairs, probability, transform or (lambda _,text: text)),
                             'regression': sum(predict(text, probability) == act for text,act in checks)}
            print(name, outcomes['summary']['all'], 'invariant', results[name]['name_effect']['invariant'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(sha(path) != val for path,val in digests.items()):
        raise ValueError('An input or the original individual changed')
    store_json(args.output / 'result.json', dict(arms=results, training=Counter(action for _,action in augmented),
               previous_training=len(training), heads=saved, boundaries=boundaries, regression_total=len(checks),
               sources={str(path): val for path,val in digests.items()}, individual_sha256=identity,
               seconds=perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('checkpoint', 'review', 'train', 'durec', 'spans', 'heads', 'output'):
        parser.add_argument(argument, type=Path)
    parser.add_argument('layers', nargs=2, type=Path)
    main(parser.parse_args())

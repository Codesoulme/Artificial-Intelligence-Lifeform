"""Measure current-turn name evidence against same-type CrossWOZ recency."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unicodedata import normalize
from zipfile import ZipFile

from scripts.audit_spora_natural_candidate_binding import (
    EXTENDED_ACTS, FILES, MODEL, SEEDS, AutoTokenizer, action_labels, capture, evaluate,
    frozen_digest, load_full_streamed, load_integrated_runtime, load_recurrent_replacements, render,
    sha, torch, using,
)
from scripts.benchmark_spora_recurrent_dialogue import extend_positions
from scripts.train_spora_recurrent_counterfactual import store_json


RECENT = (
    ('10889', 12, 5, '北京首都宾馆', 9, '北京京仪大酒店', 'ask'),
    ('2470', 16, 1, '如家商旅酒店(北京牡丹园地铁站店)', 3, '7天优品酒店(北京国贸劲松地铁站店)', 'ask'),
    ('2487', 20, 7, '喜蜗牛日料', 19, '匹夫涮肉城(黄村店)', 'ask'),
    ('10626', 14, 7, '北京锦江富园大酒店', 13, '睿士主题酒店(北京南站木樨园店)', 'ask'),
    ('10071', 10, 5, '十渡风景名胜区', 9, '玛莱特红酒庄园', 'ask'),
    ('12132', 8, 5, '北京鹏润国际大酒店', 7, '北京天伦王朝酒店', 'ask'),
    ('6854', 14, 7, '什刹海', 13, '中华民族园', 'ask'),
    ('3520', 22, 15, '慈心缘素食餐厅', 21, '王品牛排(北京亦庄店)', 'ask'),
    ('2098', 4, 1, '布丁酒店(北京团结湖店)', 3, '速8酒店(北京中关村永正店)', 'choose'),
)


def name_forms(value):
    return ''.join(normalize('NFKC', value).split()).casefold()


def named_source(row):
    text = name_forms(row['user'])
    hits = [item['source_turn'] for item in row['candidates'] if name_forms(item['title']) in text]
    return hits[0] if len(hits) == 1 else None


def from_turn(dialogue, messages, turn, candidates, source, act, group):
    if messages[turn]['role'] != 'usr' or not all(item['source_turn'] < turn for item in candidates):
        raise ValueError('Target must come after both visible proposals')
    snippets = [messages[item['source_turn']]['content'] for item in candidates]
    if any(messages[item['source_turn']]['role'] != 'sys' or item['title'] not in text
           for item, text in zip(candidates, snippets, strict=True)):
        raise ValueError('The source does not visibly name the proposed item')
    history = '\n'.join(f'{"用户" if item["role"] == "usr" else "助手"}：{item["content"]}'
                        for item in messages[:turn])
    return dict(line=dialogue, turn=turn, candidates=candidates, source=source, act=act, tag=group,
                user=messages[turn]['content'], history=history, snippets=snippets)


def candidates_for(messages, older, old_name, newer, new_name):
    candidates = ((older, old_name), (newer, new_name))
    domains = [{domain for kind, domain, slot, value in messages[position]['dialog_act']
                if kind in ('Inform', 'Recommend') and slot == '名称' and value == name}
               for position, name in candidates]
    if len(domains[0] & domains[1]) != 1:
        raise ValueError('Expected two verified names in the same domain')
    return [dict(source_turn=i, title=name) for i, name in candidates]


def examples(review, corpus):
    preceding = [from_turn(row['dialogue'], corpus[row['dialogue']]['messages'], row['turn'], row['candidates'],
                           row['candidates'][0]['source_turn'], row['act_about_older'], 'older') for row in review['rows']]
    current = []
    for dialogue, turn, old, old_name, new, new_name, act in RECENT:
        messages = corpus[dialogue]['messages']
        current.append(from_turn(dialogue, messages, turn, candidates_for(messages, old, old_name, new, new_name),
                                 new, act, 'recent'))
    for row in [*preceding, *current]:
        if named_source(row) != row['source']:
            raise ValueError('The original evidence no longer names exactly one candidate')
    controls = []
    for row in (next(row for row in preceding if row['act'] == 'choose'), next(row for row in current if row['act'] == 'choose')):
        for selected in (0, 1):
            chosen, other = row['candidates'][selected], row['candidates'][1-selected]
            controls.append({**row, 'tag': 'mixed', 'source': chosen['source_turn'],
                             'user': f'先帮我查{other["title"]}有无早餐。入住我选{chosen["title"]}。'})
        controls.append({**row, 'tag': 'uncommitted', 'source': None, 'act': 'uncommitted',
                         'user': '这两家我都还没定，麻烦先等等。'})
    return [*preceding, *current, *controls]


def main(args):
    start = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    review = json.loads(args.review.read_text(encoding='utf-8-sig'))
    archive = Path(review['source'])
    ref_path = args.heads / 'result.json'
    reference = json.loads(ref_path.read_text(encoding='utf-8'))
    headfiles = tuple(args.heads / f'action-{seed}.pt' for seed in SEEDS)
    weights = (args.checkpoint, *(MODEL / name for name in FILES),
               *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    files = (*weights, *headfiles, args.review, archive, ref_path, Path(__file__),
             Path(__file__).with_name('audit_spora_natural_candidate_binding.py'),
             Path(__file__).with_name('benchmark_spora_recurrent_dialogue.py'))
    digests = {path: sha(path) for path in files}
    prior = {Path(path).resolve(): val for path, val in reference['sources'].items()}
    if digests[archive] != review['source_sha256'] or any(prior.get(path.resolve()) != digests[path] for path in weights):
        raise ValueError('Changed corpus or model weights')
    if any(digests[path] != reference['action'][str(seed)]['sha256'] for seed,path in zip(SEEDS, headfiles, strict=True)):
        raise ValueError('Changed action head')
    with ZipFile(archive) as bundle:
        rows = examples(review, json.loads(bundle.read(review['member'])))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    native_rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != reference['individual_sha256']:
        raise ValueError('Different individual')
    starting_limit = decoder.position_table_max_position
    longest = max(len(tokenizer.encode(render(row, order, mode), add_special_tokens=False))
                  for row in rows for mode in ('history', 'source')
                  for order in ((0, 1, None), (1, None, 0), (None, 0, 1)))
    if starting_limit is not None and longest > starting_limit:
        extend_positions(decoder, native_rotary, longest)
    print(f'Longest prompt {longest}, position table {starting_limit} -> {decoder.position_table_max_position}', flush=True)
    layers = load_recurrent_replacements(decoder, args.layers, digests[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(layers, 'recurrent'):
        features, options = capture(model, tokenizer, rows)
    acts = action_labels(features, headfiles, EXTENDED_ACTS)
    explicit = [named_source(row) for row in rows]
    predictions = {'recent': [row['candidates'][-1]['source_turn'] for row in rows], 'direct_name': explicit}
    for mode, scoring in options.items():
        predictions[mode] = [row['candidates'][i]['source_turn'] if i < len(row['candidates']) else None
                             for row,i in zip(rows, scoring.mean(1).argmax(-1).tolist(), strict=True)]
    predictions['prefer_name'] = [candidate if candidate is not None else inferred for candidate,inferred in
                                   zip(explicit, predictions['history'], strict=True)]
    results = {name: evaluate(rows, guesses, acts) for name,guesses in predictions.items()}
    if identity != frozen_digest(runtime.organism, runtime.state) or any(sha(path) != digest for path,digest in digests.items()):
        raise ValueError('An input or source individual changed')
    args.output.mkdir(parents=True)
    fields = ('line', 'turn', 'source', 'act', 'tag')
    store_json(args.output / 'result.json', dict(rows=[{key: row[key] for key in fields} for row in rows], results=results,
               sources={str(path): digest for path,digest in digests.items()}, individual_sha256=identity,
               position_table=dict(initial=starting_limit, active=decoder.position_table_max_position, longest=longest),
               seconds=perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated()))
    for name,result in results.items():
        print(name, result['summary']['all'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('checkpoint', 'review', 'heads', 'output'):
        parser.add_argument(argument, type=Path)
    parser.add_argument('layers', nargs=2, type=Path)
    main(parser.parse_args())

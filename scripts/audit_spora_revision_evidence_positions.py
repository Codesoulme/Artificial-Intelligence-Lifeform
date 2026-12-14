"""Move updated and retained fields independently in a fixed-length Chinese dialogue."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_chat_backbones import FILES, reply
from scripts.audit_spora_revision_factors import SINGLE_QUESTIONS, TRANSFER
from scripts.audit_spora_hybrid_language_recovery import FIELD_NAMES
from scripts.benchmark_spora_recurrent_dialogue import (
    MODEL, SOURCE, AutoTokenizer, encode, exchange, extend_positions, frozen_digest, load_full_streamed,
    load_integrated_runtime, recall_prompts, sha, torch, using,
)
from scripts.train_spora_dialogue_composition import settings_for
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.research_recurrent_decode import load_recurrent_replacements


POSITIONS = 2048
PLACEMENTS = tuple(product(('far', 'near'), repeat=2))
ANSWER_FIELDS = ('new', 'keep')


def build_prompts(tokenizer):
    source = json.loads(SOURCE.read_text(encoding='utf-8'))
    source['recall'] = json.loads(TRANSFER.read_text(encoding='utf-8'))
    prompts = []
    for row in recall_prompts(tokenizer, source, extended=True):
        if row['length'] != 'extended':
            continue
        name, variant, values = (row[key] for key in ('case', 'variant', 'values'))
        changed_name, held_name = FIELD_NAMES[name]
        initial = []
        exchange(initial, f'最先登记的{changed_name}是{values["old"]}。', '知道了。')
        evidence = {field: [] for field in ANSWER_FIELDS}
        exchange(evidence['new'], f'{changed_name}现已改为{values["new"]}。', '记好了。')
        exchange(evidence['keep'], f'{held_name}一直是{values["keep"]}。', '记好了。')
        filler = row['history'][4:]
        if any(value in turn['content'] for turn in filler for value in values.values()):
            raise ValueError('A distractor repeats an evaluated value')
        order = ANSWER_FIELDS if not variant else tuple(reversed(ANSWER_FIELDS))
        lengths = {key: set() for key in ('both', *ANSWER_FIELDS)}
        questions = dict(zip(lengths, (row['question'], *SINGLE_QUESTIONS[name]), strict=True))
        for new_position, keep_position in PLACEMENTS:
            placement = dict(zip(ANSWER_FIELDS, (new_position, keep_position), strict=True))
            early = [turn for field in order if placement[field] == 'far' for turn in evidence[field]]
            late = [turn for field in order if placement[field] == 'near' for turn in evidence[field]]
            history = [*initial, *early, *filler, *late]
            positions = {field: history.index(evidence[field][0]) for field in ANSWER_FIELDS}
            for field, question in questions.items():
                messages = [*history, {'role': 'user', 'content': question}]
                rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                text = rendered + '</think>\n\n'
                encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                ids = encoded.input_ids
                if ids != encode(tokenizer, messages) or len(ids) + 48 > POSITIONS:
                    raise ValueError('The prompt does not match the normal generation path or position budget')
                lengths[field].add(len(ids))
                distance = {}
                for key, value in values.items():
                    if text.count(value) != 1:
                        raise ValueError(f'Expected one occurrence of {key} in the rendered input')
                    start = text.index(value)
                    indices = [i for i, (left, right) in enumerate(encoded.offset_mapping)
                               if left < right and left < start + len(value) and start < right]
                    if not indices:
                        raise ValueError('No tokens overlap the value span')
                    distance[key] = len(ids) - 1 - indices[-1]
                if any((distance[key] > 1000) != (placement[key] == 'far') for key in ANSWER_FIELDS):
                    raise ValueError(f'Unexpected evidence distance {distance}')
                prompts.append({'case': name, 'variant': variant, 'key': field, 'placement': placement,
                                'positions': positions, 'distance': distance, 'values': values, 'history': history,
                                'question': question, 'ids': ids})
        if any(len(group) != 1 for group in lengths.values()):
            raise ValueError(f'Input token count changed across placements for {name}')
    return prompts


def grade_response(answer, values, key):
    mentions = {field: value in answer['answer'] for field, value in values.items()}
    requested = ANSWER_FIELDS if key == 'both' else (key,)
    passed = answer['eos'] and not mentions['old'] and all(mentions[field] for field in requested)
    return {'mentions': mentions, 'passed': passed}


def measure(decoder, tokenizer, prompts, *, single_fields):
    settings = settings_for(decoder, tokenizer, 48)
    rows, counts = [], {}
    for row in prompts:
        key, place = row['key'], row['placement']
        if key != 'both' and (not single_fields or place['new'] == place['keep']):
            continue
        response = reply(decoder, tokenizer, row['history'], row['question'], expected_prompt=row['ids'], **settings)
        outcome = grade_response(response, row['values'], key)
        group = '/'.join((place['new'], place['keep'], key))
        counts.setdefault(group, Counter()).update(cases=1, passed=outcome['passed'], ended=response['eos'],
                                                   **outcome['mentions'])
        rows.append({name: value for name, value in row.items() if name not in ('ids', 'history')}
                    | response | outcome)
        if len(rows) % 10 == 0:
            print(f'Scored {len(rows)} responses', flush=True)
    return {'summary': counts, 'rows': rows}


@torch.inference_mode()
def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    start = perf_counter()
    torch.set_num_threads(2)
    paths = (Path(__file__), SOURCE, TRANSFER, args.checkpoint, *(MODEL / name for name in FILES),
             *(folder / name for folder in args.candidates for name in ('attention.pt', 'comparison.json')))
    sources = {path: sha(path) for path in paths}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    prompts = build_prompts(tokenizer)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    base.lm_head.to(base.device)
    individual = frozen_digest(runtime.organism, runtime.state)
    replacements = load_recurrent_replacements(decoder, args.candidates, sources[args.checkpoint])
    if tuple(replacements) != (19, 22, 24):
        raise ValueError('Expected two established layers and the trained third layer')
    selected = {index: replacements[index] for index in (19, 22)}
    arms = {}
    torch.cuda.reset_peak_memory_stats()
    for name, layout in (('two_layers', selected), ('three_layers', replacements)):
        began = perf_counter()
        with using(layout, 'recurrent'):
            arm = measure(decoder, tokenizer, prompts, single_fields=name == 'two_layers')
        arms[name] = {**arm, 'layers': list(layout), 'seconds': perf_counter() - began}
        print(name, arm['summary'], flush=True)
    if (individual != frozen_digest(runtime.organism, runtime.state)
            or any(sha(path) != digest for path, digest in sources.items())):
        raise ValueError('An input or the individual changed')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    store_json(args.output, {'arms': arms, 'individual_sha256': individual,
                             'sources': {str(path): value for path, value in sources.items()},
                             'seconds': perf_counter() - start, 'peak_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('candidates', nargs=3, type=Path)
    main(parser.parse_args())

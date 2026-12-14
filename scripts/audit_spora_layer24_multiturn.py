"""Evaluate the bounded layer-24 opening on new Chinese multiround dialogue."""

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter
from unicodedata import normalize

from scripts.audit_spora_layer24_opening_window import (
    FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    reply, store_json, torch, using,
)
from scripts.benchmark_spora_recurrent_dialogue import encode, exchange, grade, timed_decode
from spora.research_opening_exact_attention import OpeningExactAttention


PUBLIC_KEYS = ('1162:10:zh', '1220:11:zh', '2015:18:zh', '3690:12:zh')
LENGTHS = (128, 768, 1536)
REPEATS = 3
DECODE_STEPS = 8


def multi_if_cases(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        selected = {row['key']: row for row in csv.DictReader(source) if row['key'] in PUBLIC_KEYS}
    cases = []
    for key in PUBLIC_KEYS:
        row = selected[key]
        if row['language'] != 'Chinese' or row['turn_index'] != '0':
            raise ValueError('Expected a Chinese three-turn dialogue')
        turns = []
        for number in (1, 2, 3):
            prompt = json.loads(row[f'turn_{number}_prompt'])
            ids = json.loads(row[f'turn_{number}_instruction_id_list'])
            params = [json.loads(value) for value in json.loads(row[f'turn_{number}_kwargs'])]
            if prompt['role'] != 'user':
                raise ValueError('Expected a user prompt')
            turns.append((prompt['content'], tuple(zip(ids, params, strict=True))))
        cases.append({'name': key, 'skill': 'multi_if', 'turns': turns})
    return cases


def literal_constraint(answer, name, params):
    text = normalize('NFKC', answer).strip()
    if name == 'punctuation:no_comma':
        return ',' not in text and '、' not in text
    if name == 'detectable_format:title':
        return bool(re.search(r'<<[^<>\n]+>>', text))
    if name == 'startend:quotation':
        return len(text) > 2 and (text[0], text[-1]) in (('"', '"'), ('“', '”'))
    if name == 'startend:end_checker':
        return text.endswith(normalize('NFKC', params['end_phrase']))
    if name == 'keywords:existence':
        return all(normalize('NFKC', word).casefold() in text.casefold() for word in params['keywords'])
    if name == 'keywords:forbidden_words':
        return all(normalize('NFKC', word).casefold() not in text.casefold() for word in params['forbidden_words'])
    raise ValueError(f'Unsupported constraint {name}')


def evaluate(decoder, tokenizer, cases):
    rows = []
    for case in cases:
        history, turns = [], []
        public = case['skill'] == 'multi_if'
        limit = 160 if public else 64
        for question, *requirements in case['turns']:
            prompt = encode(tokenizer, [*history, {'role': 'user', 'content': question}])
            if len(prompt) + limit > POSITIONS:
                raise ValueError('The dialogue exceeds the shared position budget')
            answer = reply(decoder, tokenizer, history, question, device='cuda', deepseek=True,
                           limit=limit, eos=[tokenizer.eos_token_id], expected_prompt=prompt)
            criteria = None
            if public:
                criteria = [literal_constraint(answer['answer'], name, params) for name, params in requirements[0]]
                passes = bool(answer['eos'] and all(criteria))
            else:
                passes = grade(answer, *requirements)
            turns.append({'question': question, **answer, 'passed': passes, 'public_criteria': criteria})
            exchange(history, question, answer['answer'])
        rows.append({'name': case['name'], 'skill': case['skill'], 'turns': turns})
    return rows


def summarize(rows):
    summary = {}
    for skill in ('revision', 'reference', 'approval', 'multi_if'):
        subset = [row for row in rows if row['skill'] == skill]
        summary[skill] = {
            'turns': sum(len(row['turns']) for row in subset),
            'passed': sum(turn['passed'] for row in subset for turn in row['turns']),
            'final_passed': sum(row['turns'][-1]['passed'] for row in subset),
            'all_passed': sum(all(turn['passed'] for turn in row['turns']) for row in subset),
            'scenarios': len(subset),
            'eos': sum(turn['eos'] for row in subset for turn in row['turns']),
        }
    return summary


def benchmark(decoder, tokenizer, layouts, scenarios):
    tokens = tokenizer.encode('\n'.join(turn[0] for case in scenarios for turn in case['turns']),
                              add_special_tokens=False)
    tokens *= (max(LENGTHS) + len(tokens) - 1) // len(tokens)
    numbers = {}
    modes = list(layouts)
    for length in LENGTHS:
        ids = torch.tensor([tokens[:length]], device=decoder.base.device)
        samples = {mode: [] for mode in modes}
        for layout in layouts.values():
            with using(layout, 'recurrent'):
                timed_decode(decoder, ids, DECODE_STEPS)
        for offset in range(REPEATS):
            for mode in modes[offset:] + modes[:offset]:
                with using(layouts[mode], 'recurrent'):
                    samples[mode].append(timed_decode(decoder, ids, DECODE_STEPS))
        statistics = {}
        for mode, measurements in samples.items():
            statistics[mode] = {
                **{name: median(row[name] for row in measurements) for name in (
                    'first_token_ms', 'decode_ms_per_token', 'peak_allocated_bytes', 'initial_allocated_bytes')},
                'prefill_cache_bytes': sum(measurements[0]['prefill_cache_bytes'].values()),
                'final_cache_bytes': sum(measurements[0]['final_cache_bytes'].values()),
                'layer24_prefill_bytes': measurements[0]['prefill_cache_bytes'][24],
                'layer24_final_bytes': measurements[0]['final_cache_bytes'][24],
            }
        numbers[length] = {'medians': statistics, 'samples': samples}
        print(length, {mode: (round(row['first_token_ms']), row['final_cache_bytes'])
                       for mode, row in statistics.items()}, flush=True)
    return numbers


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(2)
    model_files = (args.checkpoint, *(MODEL / name for name in FILES),
                   *(folder / name for folder in (args.layer22, args.layer24)
                     for name in ('attention.pt', 'comparison.json')))
    source_files = (*model_files, args.scenarios, args.multi_if, args.prior, Path(__file__),
                    Path('spora/research_opening_exact_attention.py'), Path('spora/research_recurrent_decode.py'),
                    Path('scripts/benchmark_spora_recurrent_dialogue.py'))
    sources = {path: digest(path) for path in source_files}
    prior = json.loads(args.prior.read_text(encoding='utf-8'))
    pinned = {Path(path).resolve(): sha for path, sha in prior['sources'].items()}
    if any(pinned.get(path.resolve()) != sources[path] for path in (
            *model_files, Path('spora/research_opening_exact_attention.py'), Path('spora/research_recurrent_decode.py'))):
        raise ValueError('The new evaluation must use the audited candidate and weights')
    scenarios = json.loads(args.scenarios.read_text(encoding='utf-8'))
    cases = [*scenarios, *multi_if_cases(args.multi_if)]
    names = {case['name'] for case in cases}
    if len(names) != len(cases) or any(len(case['turns']) != 3 for case in cases):
        raise ValueError('Expected distinct three-turn dialogues')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    args.output.mkdir(parents=True, exist_ok=False)
    store_json(args.output / 'cases.json', {'cases': cases, 'public_keys': PUBLIC_KEYS})
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    layers = load_recurrent_replacements(decoder, (args.layer22, args.layer24), sources[args.checkpoint])
    if tuple(layers) != (22, 24):
        raise ValueError('Unexpected recurrent layer layout')
    block, layer24 = layers[24]
    opening = OpeningExactAttention(layer24.source, layer24.core, include_far=layer24.include_far,
                                    history_projection=layer24.history_projection).eval()
    layouts = {'layer22': {22: layers[22]}, 'recurrent': layers,
               'bounded': {22: layers[22], 24: (block, opening)}}
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('The previous evaluation used a different individual')
    base.lm_head.to(base.device)
    torch.cuda.empty_cache()
    scores = {}
    for name, layout in layouts.items():
        with using(layout, 'recurrent'):
            rows = evaluate(decoder, tokenizer, cases)
        scores[name] = summarize(rows)
        store_json(args.output / f'{name}.json', {'rows': rows, 'summary': scores[name]})
        print(name, scores[name], flush=True)
    timings = benchmark(decoder, tokenizer, layouts, scenarios)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('A protected source or original individual changed')
    store_json(args.output / 'result.json', {'summary': scores, 'benchmark': timings,
               'decode_steps': DECODE_STEPS, 'repeats': REPEATS, 'individual_sha256': identity,
               'seconds': perf_counter() - start, 'sources': {str(path): sha for path, sha in sources.items()}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'layer24', 'scenarios', 'multi_if', 'prior', 'output'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())

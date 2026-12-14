"""Trace two-hop retrieval through generated intermediate values on frozen SPORA."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from time import perf_counter

from scripts.audit_spora_field_evidence_distance import (
    FILES, FILLER, MODEL, POSITIONS, AutoTokenizer, digest, encode, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, reply, store_json, torch, using,
)


BUDGET = 40
SOURCES = (
    ('folder', ('白桦组', '雨竹组'), ('青袋册', '橙页册'), ('429713', '862507'),
     '文件夹', '封签码', '使用', '的封签码为'),
    ('box', ('纸作组', '木作组'), ('银扣盒', '松皮盒'), ('704518', '236947'),
     '物料盒', '登记码', '使用', '的登记码为'),
)
ARRANGEMENTS = {
    'near': ('filler', 'roles', 'codes'),
    'far': ('roles', 'codes', 'filler'),
    'far_reversed': ('codes', 'roles', 'filler'),
}
INTERVENTIONS = {'original': (False, False), 'swap_first': (True, False), 'swap_second': (False, True)}


def cases():
    for name, teams, objects, values, noun, label, relation, value_relation in SOURCES:
        for variant, (swap_first, swap_second) in INTERVENTIONS.items():
            chosen_objects = objects[::-1] if swap_first else objects
            chosen_values = values[::-1] if swap_second else values
            roles = f'登记两组用的{noun}：{teams[0]}{relation}{chosen_objects[0]}，{teams[1]}{relation}{chosen_objects[1]}。'
            code = f'另记{noun}的编号：{objects[0]}{value_relation}{chosen_values[0]}，{objects[1]}{value_relation}{chosen_values[1]}。'
            lookup = dict(zip(objects, chosen_values, strict=True))
            target, rival = chosen_objects
            segments = {'roles': ((roles, '已记录两组的对应安排。'),),
                        'codes': ((code, '已记录两项编号。'),), 'filler': FILLER}
            for order, blocks in ARRANGEMENTS.items():
                history = [(role, text) for block in blocks for turn in segments[block]
                           for role, text in zip(('user', 'assistant'), turn, strict=True)]
                yield {'scenario': name, 'variant': variant, 'arrangement': order,
                       'question': f'按前面两条登记，{teams[0]}用的{noun}对应哪个{label}？只报数字。',
                       'first_question': f'按前面的登记，{teams[0]}用的{noun}叫什么？只报名。',
                       'second_template': f'按前面的登记，{{object}}的{label}是什么？只报数字。',
                       'objects': objects, 'object': target, 'rival': rival,
                       'value': lookup[target], 'rival_value': lookup[rival], 'history': history}


def as_messages(case):
    return [{'role': role, 'content': text} for role, text in case['history']]


def measure_lengths(tokenizer, rows):
    lengths = defaultdict(set)
    for case in rows:
        prompt = encode(tokenizer, [*as_messages(case), {'role': 'user', 'content': case['question']}])
        lengths[case['scenario']].add(len(prompt))
        if len(prompt) + BUDGET > POSITIONS:
            raise ValueError('Dialogue exceeds the trained position capacity')
        case['prompt_tokens'] = len(prompt)
    if any(len(group) != 1 for group in lengths.values()):
        raise ValueError(f'Counterfactual changed a dialogue budget: {dict(lengths)}')


def code_present(answer, value):
    return bool(re.search(r'(?<![0-9])' + value + r'(?![0-9])', answer['answer']))


def check_code(answer, value, rival_value):
    return answer['eos'] and code_present(answer, value) and not code_present(answer, rival_value)


def phase(model, tokenizer, cases, *, trace):
    rows = []
    for case in cases:
        history = as_messages(case)

        def generate(question):
            ids = encode(tokenizer, [*history, {'role': 'user', 'content': question}])
            if len(ids) + BUDGET > POSITIONS:
                raise ValueError('Diagnostic query exceeded the model position table')
            return reply(model, tokenizer, history, question, device='cuda', deepseek=True,
                         limit=BUDGET, eos=[tokenizer.eos_token_id], expected_prompt=ids)

        direct = generate(case['question'])
        completed = {'case': case, 'direct': direct,
                     'direct_correct': check_code(direct, case['value'], case['rival_value']),
                     'direct_rival': check_code(direct, case['rival_value'], case['value'])}
        if trace:
            first = generate(case['first_question'])
            named = [name for name in case['objects'] if name in first['answer']]
            observed = named[0] if first['eos'] and len(named) == 1 else None
            second = generate(case['second_template'].format(object=case['object']))
            if observed is None:
                final = None
            elif observed == case['object']:
                # The second query is identical to the independent second hop.
                final = second
            else:
                final = generate(case['second_template'].format(object=observed))
            completed.update(first=first, second=second, routed=final, first_result=observed,
                             first_correct=observed == case['object'],
                             second_correct=check_code(second, case['value'], case['rival_value']),
                             routed_correct=final is not None and check_code(final, case['value'], case['rival_value']))
        rows.append(completed)
        print('trace' if trace else 'additional layout', case['scenario'], case['arrangement'], case['variant'],
              {key: value for key, value in completed.items() if key.endswith('_correct')}, flush=True)
    return rows


def summary(rows):
    categories = defaultdict(Counter)
    scenario_groups = defaultdict(list)
    for row in rows:
        case = row['case']
        tags = ('all', case['arrangement'], case['variant'], case['scenario'])
        for group in tags:
            counter = categories[group]
            counter['total'] += 1
            for key in ('direct_correct', 'direct_rival', 'first_correct', 'second_correct', 'routed_correct'):
                if key in row:
                    counter[key] += row[key]
            if 'first_correct' in row:
                counter['both_separate'] += row['first_correct'] and row['second_correct']
                counter['direct_failed_with_both_separate'] += (
                    not row['direct_correct'] and row['first_correct'] and row['second_correct'])
        scenario_groups[case['scenario'], case['arrangement']].append(row)
    intervention_passes = {key: sum(all(row[key] for row in group) for group in scenario_groups.values())
                           for key in ('direct_correct', 'routed_correct') if key in rows[0]}
    return {'categories': {key: dict(item) for key, item in categories.items()}, 'joint_variant_passes': intervention_passes,
            'joint_variant_total': len(scenario_groups)}


@torch.inference_mode()
def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    files = (Path(__file__), Path('scripts/audit_spora_field_evidence_distance.py'), args.checkpoint,
             *(MODEL / name for name in FILES),
             *(layer / name for layer in (args.layer22, args.layer24) for name in ('attention.pt', 'comparison.json')))
    sources = {path: digest(path) for path in files}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    test = list(cases())
    measure_lengths(tokenizer, test)
    store_json(args.output / 'cases.json', {'cases': test})
    print('prepared', len(test), 'matched cases', {item['scenario']: item['prompt_tokens'] for item in test}, flush=True)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    model = runtime.decoder.eval().requires_grad_(False)
    if model.position_table_max_position < POSITIONS:
        extend_positions(model, rotary, POSITIONS)
    layers = load_recurrent_replacements(model, (args.layer22, args.layer24), sources[args.checkpoint])
    if tuple(layers) != (22, 24):
        raise ValueError('Expected frozen layer 22 and layer 24')
    identity = frozen_digest(runtime.organism, runtime.state)
    torch.cuda.empty_cache()
    base.lm_head.to(base.device)
    result = {}
    for name, layout, trace in (('layer22', {22: layers[22]}, True), ('layers22_24', layers, False)):
        with using(layout, 'recurrent'):
            rows = phase(model, tokenizer, test, trace=trace)
        result[name] = {'rows': rows, 'summary': summary(rows)}
        store_json(args.output / f'{name}.json', result[name])
        print(name, result[name]['summary']['categories']['all'], result[name]['summary']['joint_variant_passes'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(p) != value for p, value in sources.items()):
        raise ValueError('A verified source or individual changed through diagnosis')
    store_json(args.output / 'result.json', {'arms': result, 'source_hashes': {str(path): val for path, val in sources.items()},
               'individual_sha256': identity, 'seconds': perf_counter() - started,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'layer24', 'output'):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())

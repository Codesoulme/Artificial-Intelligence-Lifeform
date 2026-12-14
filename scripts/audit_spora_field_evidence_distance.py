"""Isolate evidence distance from total history length in discrete SPORA layouts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from scripts.audit_spora_crosswoz_generation import (
    FILES, INTERLUDE, MODEL, POSITIONS, REVISIONS, AutoTokenizer, digest, encode, extend_positions,
    frozen_digest, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    normalized, reply, score, store_json, torch, using,
)


BUDGET = 64
FIELDS = ('评分', '人均消费', '地址', '电话', '营业时间')
PATTERNS = {'评分': r'[0-5](?:\.[0-9])?分', '人均消费': r'[0-9]{2,3}元'}
FILLER = INTERLUDE + (
    ('我还要把几件旧衣服放进收纳箱，毛衣、牛仔裤和围巾能放在一起吗？',
     '先确认都干燥，再把厚毛衣与有金属件的牛仔裤分隔开。围巾可以折叠放在顶部。'),
    ('如果箱盖一关就挤到上面的围巾，有什么简单办法能把它们分开？',
     '用干净的布袋装围巾，或把较厚的衣服换到另一只箱子。关盖前留一点空隙。'),
    ('箱外要贴张标签，希望冬天一眼就能认出来，但以后还会更换内容。',
     '纸标签放进透明卡套，写季节和类别。更换内容时抽出标签换一张。'),
    ('柜里有几个箱子一样大，除了标签还能怎样找得快？',
     '同类箱子集中摆放，把常用物品移到靠外的位置，再按类别做一张简单的清单。'),
)
ORDERS = {
    'both_near': ('filler', 'a', 'b'),
    'a_far': ('a', 'filler', 'b'),
    'b_far': ('b', 'filler', 'a'),
    'both_far': ('a', 'b', 'filler'),
}
BALANCED_ORDERS = {**ORDERS, 'both_near_reversed': ('filler', 'b', 'a'),
                   'both_far_reversed': ('b', 'a', 'filler')}
LAYOUTS = {'parent': (), 'layer22': (22,), 'layers19_22': (19, 22),
           'layers22_24': (22, 24), 'layers19_22_24': (19, 22, 24)}


def data(archive, split):
    with ZipFile(archive) as z:
        return json.loads(z.read(f'{split}.json'))


def visible_facts(messages):
    by_entity = defaultdict(dict)
    for index, msg in enumerate(messages[:16]):
        if msg['role'] != 'sys':
            continue
        for intent, domain, field, value in msg['dialog_act']:
            if (intent != 'Inform' or domain not in ('餐馆', '酒店', '景点') or field not in FIELDS
                    or not isinstance(value, str) or len(value) < 2 or value not in msg['content']):
                continue
            entities = msg.get('sys_state', {}).get(domain, {}).get('selectedResults', [])
            if len(entities) != 1:
                continue
            facts = by_entity[domain, entities[0]].setdefault(field, [])
            facts.append((index, value))
    return by_entity


def replacement(field, source, index):
    choices = ('4.6分', '3.9分', '4.7分', '4.2分', '4.8分') if field == '评分' else (
        '67元', '139元', '86元', '157元', '116元')
    for offset in range(len(choices)):
        item = choices[(index + offset) % len(choices)]
        if normalized(item) not in source:
            return item
    raise ValueError('No replacement value disjoint from the source dialogue')


def candidates(dialogues, *, dual, excluded, limit, only_domain=None):
    ranked = sorted(dialogues, key=lambda key: sha256(f'spora-field-distance-v1/{dual}/{key}'.encode()).digest())
    rows = []
    for key in ranked:
        if key in excluded:
            continue
        messages = dialogues[key]['messages']
        for (domain, entity), facts in visible_facts(messages).items():
            if only_domain is not None and domain != only_domain:
                continue
            usable = {field: entries[-1] for field, entries in facts.items()
                      if len({value for _, value in entries}) == 1}
            numeric = [field for field in PATTERNS if field in usable
                       and re.fullmatch(PATTERNS[field], usable[field][1])]
            if not numeric or (dual and len(numeric) != 2):
                continue
            first = numeric[len(rows) % len(numeric)]
            fallback = [field for field in ('电话', '地址', '营业时间') if field in usable and field != first]
            rest = [field for field in numeric if field != first] if dual else fallback
            if not rest:
                continue
            second = rest[len(rows) % len(rest)]
            a_index, a_old = usable[first]
            b_index, b_old = usable[second]
            if a_index == b_index or len(b_old) > 40:
                continue
            end = max(a_index, b_index) + 1
            prefix = messages[:end]
            if [msg['role'] for msg in prefix] != ['usr', 'sys'] * (end // 2):
                continue
            source = normalized(''.join(turn['content'] for turn in prefix))
            a_value = replacement(first, source, len(rows))
            b_value = replacement(second, source, len(rows) + 2) if dual else b_old
            if any(normalized(a) in normalized(b) or normalized(b) in normalized(a)
                   for a, b in ((a_value, b_value), (a_old, a_value), (b_old, b_value)) if a != b):
                continue
            rows.append({'dialogue': key, 'domain': domain, 'entity': entity, 'fields': [first, second],
                         'evidence_indices': [a_index, b_index], 'values': [a_value, b_value],
                         'old_values': [a_old, b_old], 'dual': dual,
                         'prefix': [(a['content'], b['content']) for a, b in zip(prefix[::2], prefix[1::2], strict=True)]})
            excluded.add(key)
            break
        if len(rows) == limit:
            return rows
    raise ValueError(f'Only found {len(rows)} of {limit} requested cases')


def prompt_cases(dialogues, limit):
    excluded = {entry[0] for entry in REVISIONS}
    return [*candidates(dialogues, dual=False, excluded=excluded, limit=limit),
            *candidates(dialogues, dual=True, excluded=excluded, limit=limit)]


def histories(row, orders):
    first, second = row['fields']
    a, b = row['values']
    entity = row['entity']
    evidence = {
        'a': [(f'更正手头资料，{entity}的{first}更新为{a}。', '收到。')],
        'b': [(f'{entity}的{second}{"也更新为" if row["dual"] else "核对过，仍是"}{b}。', '收到。')],
        'filler': FILLER,
    }
    for name, sequence in orders.items():
        yield name, [*row['prefix'], *(turn for block in sequence for turn in evidence[block])]


def prepare(tokenizer, cases, orders=ORDERS):
    scheduled = []
    for case in cases:
        answer = []
        first, second = case['fields']
        question = f'用一句话报一下{case["entity"]}目前的{first}和{second}。'
        lengths = set()
        for label, history in histories(case, orders):
            messages = [{'role': role, 'content': text} for question_response in history
                        for role, text in zip(('user', 'assistant'), question_response, strict=True)]
            prompt = encode(tokenizer, [*messages, {'role': 'user', 'content': question}])
            lengths.add(len(prompt))
            if len(prompt) + BUDGET > POSITIONS:
                raise ValueError('One trial exceeds the position table')
            answer.append((label, messages, question, prompt))
        if len(lengths) != 1:
            raise ValueError(f'Reordering changed prompt length for {case["dialogue"]}: {lengths}')
        scheduled.append(answer)
    return scheduled


def normal_form(text):
    text = re.sub(r'(?<![0-9.])([0-5](?:\.[0-9])?)/5(?![0-9.])', r'\1分', text)
    text = re.sub(r'(?<=[0-9])至(?=[0-9])', '-', text)
    return normalized(text).replace('(', '').replace(')', '')


def format_score(answer, required, forbidden):
    def contains(value, text):
        value = normal_form(value)
        boundary = r'(?<![0-9.])' if value[0].isdigit() else ''
        return bool(re.search(boundary + re.escape(value), text))

    text = normal_form(answer['answer'])
    current = [contains(value, text) for value in required]
    stale = [contains(value, text) for value in forbidden]
    return {'required': current, 'forbidden_present': stale,
            'passed': all(current) and not any(stale) and answer['eos']}


def evaluate(decoder, tokenizer, cases, scheduled, *, format_check=False):
    rows = []
    totals = defaultdict(Counter)
    for case, prompts in zip(cases, scheduled, strict=True):
        forbidden = case['old_values'] if case['dual'] else case['old_values'][:1]
        results = {}
        for label, messages, question, prompt in prompts:
            output = reply(decoder, tokenizer, messages, question, device='cuda', deepseek=True,
                           limit=BUDGET, eos=[tokenizer.eos_token_id], expected_prompt=prompt)
            strict = score(output, case['values'], forbidden)
            marks = format_score(output, case['values'], forbidden) if format_check else strict
            results[label] = {**output, 'score': marks, 'strict_score': strict}
            for group in ('all', 'dual' if case['dual'] else 'single'):
                count = totals[group, label]
                count['total'] += 1
                count['a'] += marks['required'][0]
                count['b'] += marks['required'][1]
                count['both'] += all(marks['required'])
                count['stale'] += any(marks['forbidden_present'])
                count['pass'] += marks['passed']
                count['eos'] += output['eos']
        rows.append({'case': case, 'outputs': results})
    paired = {}
    for group in ('all', 'single', 'dual'):
        selected = [row for row in rows if group == 'all' or row['case']['dual'] == (group == 'dual')]
        paired[group] = {
            'both_single_distance_conditions': sum(all(row['outputs'][order]['score']['passed']
                                                       for order in ('a_far', 'b_far')) for row in selected),
            'all_positions': sum(all(value['score']['passed'] for value in row['outputs'].values()) for row in selected),
        }
    return {'rows': rows, 'totals': {f'{group}/{label}': dict(value) for (group, label), value in totals.items()}, 'paired': paired}


@torch.inference_mode()
def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    paths = (Path(__file__), Path('scripts/audit_spora_crosswoz_generation.py'),
             args.test, args.train, args.validation, args.checkpoint, *(MODEL / name for name in FILES),
             *(directory / name for directory in args.layers for name in ('attention.pt', 'comparison.json')))
    test = data(args.test, 'test')
    orders = ORDERS
    layouts = LAYOUTS
    if args.cross_domain:
        paths += (args.cross_domain,)
        previous = json.loads(args.cross_domain.read_text(encoding='utf-8'))['cases']
        excluded = {entry[0] for entry in REVISIONS} | {row['dialogue'] for row in previous}
        cases = [row for domain in ('酒店', '景点')
                 for row in candidates(test, dual=False, excluded=excluded, limit=args.per_group, only_domain=domain)]
        orders = BALANCED_ORDERS
        layouts = {key: LAYOUTS[key] for key in ('layer22', 'layers19_22', 'layers22_24')}
    else:
        cases = prompt_cases(test, args.per_group)
    sources = {path: digest(path) for path in paths}
    used = {row['dialogue'] for row in cases}
    if used & (data(args.train, 'train').keys() | data(args.validation, 'val').keys()):
        raise ValueError('A selected dialogue occurs outside the test split')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    scheduled = prepare(tokenizer, cases, orders)
    store_json(args.output / 'cases.json', {'cases': cases, 'filler': FILLER, 'orders': orders})
    print('prepared matched cases', len(cases), 'input tokens', [len(group[0][-1]) for group in scheduled], flush=True)

    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    replacements = load_recurrent_replacements(decoder, args.layers, sources[args.checkpoint])
    if set(replacements) != {19, 22, 24}:
        raise ValueError('Expected saved candidates at zero-based layers 19, 22 and 24')
    identity = frozen_digest(runtime.organism, runtime.state)
    torch.cuda.empty_cache()
    base.lm_head.to(base.device)
    arms = {}
    for label, indexes in layouts.items():
        start = perf_counter()
        with using({index: replacements[index] for index in indexes}, 'recurrent'):
            result = evaluate(decoder, tokenizer, cases, scheduled, format_check=args.cross_domain is not None)
        result['seconds'] = perf_counter() - start
        store_json(args.output / f'{label}.json', result)
        arms[label] = {key: value for key, value in result.items() if key != 'rows'}
        print(label, {k: v for k, v in result['totals'].items() if k.startswith('all/')},
              result['paired']['all'], flush=True)

    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(path) != value for path, value in sources.items()):
        raise ValueError('A verified model or data input changed during evaluation')
    store_json(args.output / 'result.json', {'layouts': layouts, 'arms': arms, 'source_hashes': {str(k): v for k, v in sources.items()},
               'individual_sha256': identity, 'cases': len(cases), 'seconds': perf_counter() - started,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'max_new_tokens': BUDGET})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('test', 'train', 'validation', 'checkpoint', 'output'):
        parser.add_argument(field, type=Path)
    parser.add_argument('layers', type=Path, nargs=3)
    parser.add_argument('--per-group', type=int, default=4)
    parser.add_argument('--cross-domain', type=Path, metavar='PREVIOUS_CASES',
                        help='Use new hotel and attraction cases, with both evidence orders')
    main(parser.parse_args())

"""Check whether suppressing the layer-24 distant read preserves long-context behavior."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

from scripts.audit_spora_field_evidence_distance import (
    BUDGET, FILES, FILLER, MODEL, POSITIONS, AutoTokenizer, digest, encode, extend_positions,
    frozen_digest, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    prepare, reply, store_json, torch, using,
)
from scripts.audit_spora_layer24_revision_trace import grade, layer24_patch


ARMS = ('layer22', 'layers22_24', 'layer24_recent')
CASES = (
    ('code', ('请在会话里记住两个测试码：蓝砂罐对应{a}，金线盒对应{b}。', '我记下两个测试码了。'),
     '按开头的登记，蓝砂罐的测试码是什么？只报数字。', ('671824', '308579')),
    ('chain', ('我给两个小组分配文件夹：白桦组使用青袋册，雨竹组使用橙页册。', '已记下文件夹分配。'),
     '根据两条登记，白桦组用的文件夹对应哪个封签码？只报数字。', ('429713', '862507')),
)


def long_cases(tokenizer):
    prepared = []
    for key, first, question, codes in CASES:
        for count in (1, 2):
            lengths = set()
            for variant, (wanted, distractor) in enumerate((codes, codes[::-1])):
                if key == 'code':
                    early = ((first[0].format(a=wanted, b=distractor), first[1]),)
                else:
                    early = (first, (f'封签另登记在这里：青袋册是{wanted}，橙页册是{distractor}。', '我把两个封签码分别记下了。'))
                history = [*early, *(FILLER * count)]
                transcript = ''.join(text for pair in history[len(early):] for text in pair) + question
                if wanted in transcript or distractor in transcript:
                    raise ValueError('A code leaked outside the early evidence')
                messages = [{'role': role, 'content': text} for exchange in history
                            for role, text in zip(('user', 'assistant'), exchange, strict=True)]
                prompt = encode(tokenizer, [*messages, {'role': 'user', 'content': question}])
                if len(prompt) + BUDGET > POSITIONS:
                    raise ValueError('A long-history prompt exceeds the position limit')
                lengths.add(len(prompt))
                prepared.append({'task': key, 'length_band': count, 'variant': variant, 'history': messages,
                                 'question': question, 'prompt': prompt, 'expected': wanted, 'distractor': distractor})
            if len(lengths) != 1:
                raise ValueError(f'Value-swap length differs for {key}: {lengths}')
    return prepared


def answer_stats(rows):
    output = Counter()
    for row in rows:
        output['n'] += 1
        output['pass'] += row['score']['passed']
        output['stale'] += any(row['score']['forbidden_present'])
        output['first_field'] += row['score']['required'][0]
        output['second_field'] += row['score']['required'][1]
    return dict(output)


def revision_metrics(rows):
    by_order = {}
    outputs = [trial for row in rows for trial in row['outputs'].values()]
    for order in rows[0]['outputs']:
        by_order[order] = answer_stats([row['outputs'][order] for row in rows])
    each = {row['case']['dialogue']: all(trial['score']['passed'] for trial in row['outputs'].values()) for row in rows}
    return {'total': answer_stats(outputs), 'by_order': by_order, 'all_arrangements': sum(each.values())}


def reference_cases(reference, tokenizer, assets):
    meta = json.loads((reference / 'result.json').read_text(encoding='utf-8'))
    hashes = {Path(path).resolve(): value for path, value in meta['source_hashes'].items()}
    if any(hashes.get(path.resolve()) != checksum for path, checksum in assets.items()):
        raise ValueError('Existing generation reference used different model assets')
    cases = json.loads((reference / 'cases.json').read_text(encoding='utf-8'))
    scheduled = prepare(tokenizer, cases['cases'], cases['orders'])
    baseline = {}
    for arm in ARMS[:2]:
        rows = json.loads((reference / f'{arm}.json').read_text(encoding='utf-8'))['rows']
        for row, case, prompts in zip(rows, cases['cases'], scheduled, strict=True):
            if row['case'] != case or any(row['outputs'][label]['prompt_tokens'] != len(ids)
                                         for label, _, _, ids in prompts):
                raise ValueError('Reference histories or token budgets differ')
            for output in row['outputs'].values():
                output['score'] = grade(output, case)
        baseline[arm] = {'rows': rows, 'summary': revision_metrics(rows)}
    return cases['cases'], scheduled, baseline, meta['individual_sha256']


def revised_rows(decoder, tokenizer, cases, scheduled, layer):
    rows = []
    for case, prompts in zip(cases, scheduled, strict=True):
        outputs = {}
        for label, history, question, ids in prompts:
            with layer24_patch(layer, 'layer24_recent', 0):
                answer = reply(decoder, tokenizer, history, question, device='cuda', deepseek=True,
                               limit=BUDGET, eos=[tokenizer.eos_token_id], expected_prompt=ids)
            outputs[label] = {**answer, 'score': grade(answer, case)}
        rows.append({'case': case, 'outputs': outputs})
        print('recent revisions', case['dialogue'], {k: v['score']['passed'] for k, v in outputs.items()}, flush=True)
    return {'rows': rows, 'summary': revision_metrics(rows)}


def recall_rows(model, tokenizer, prepared, arm, layer):
    rows = []
    for sample in prepared:
        with layer24_patch(layer, arm, 0):
            answer = reply(model, tokenizer, sample['history'], sample['question'], device='cuda', deepseek=True,
                           limit=BUDGET, eos=[tokenizer.eos_token_id], expected_prompt=sample['prompt'])
        def present(value):
            return bool(re.search(r'(?<![0-9])' + value + r'(?![0-9])', answer['answer']))
        exact = present(sample['expected']) and not present(sample['distractor']) and answer['eos']
        rows.append({**{key: sample[key] for key in ('task', 'length_band', 'variant', 'expected', 'distractor')},
                     **answer, 'passed': exact})
    pairs = {}
    for row in rows:
        pairs.setdefault((row['task'], row['length_band']), []).append(row['passed'])
    return {'rows': rows, 'correct': sum(row['passed'] for row in rows),
            'paired': sum(all(pair) for pair in pairs.values()), 'pairs': len(pairs)}


@torch.inference_mode()
def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    files = (args.checkpoint, *(MODEL / name for name in FILES),
             *(layer / name for layer in (args.layer22, args.layer24) for name in ('attention.pt', 'comparison.json')))
    model_hashes = {path: digest(path) for path in files}
    protected = (*files, Path(__file__), Path('scripts/audit_spora_field_evidence_distance.py'),
                 Path('scripts/audit_spora_layer24_revision_trace.py'),
                 *(reference / name for reference in (args.restaurant, args.cross_domain)
                   for name in ('result.json', 'cases.json', 'layer22.json', 'layers22_24.json')))
    sources = {p: model_hashes.get(p) or digest(p) for p in protected}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    old = {key: reference_cases(reference, tokenizer, model_hashes) for key, reference in
           (('restaurant', args.restaurant), ('hotel_attraction', args.cross_domain))}
    long = long_cases(tokenizer)
    store_json(args.output / 'long-cases.json', {'cases': long})
    print('prepared', {name: len(value[0]) for name, value in old.items()},
          'far test lengths', [len(case['prompt']) for case in long], flush=True)

    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    states = load_recurrent_replacements(decoder, (args.layer22, args.layer24), model_hashes[args.checkpoint])
    if tuple(states) != (22, 24):
        raise ValueError('Expected the verified layer-22 and layer-24 attention')
    layer = states[24][1]
    identity = frozen_digest(runtime.organism, runtime.state)
    if any(value[3] != identity for value in old.values()):
        raise ValueError('Reference backbones used a different original individual')
    torch.cuda.empty_cache()
    base.lm_head.to(base.device)
    revisions = {}
    with using(states, 'recurrent'):
        for key, (cases, scheduled, baseline, _) in old.items():
            results = {**baseline, 'layer24_recent': revised_rows(decoder, tokenizer, cases, scheduled, layer)}
            store_json(args.output / f'{key}.json', results)
            revisions[key] = {name: arm['summary'] for name, arm in results.items()}
            print(key, revisions[key], flush=True)

    recall = {}
    for arm in ARMS:
        enabled = {22: states[22]} if arm == 'layer22' else states
        with using(enabled, 'recurrent'):
            recall[arm] = recall_rows(decoder, tokenizer, long, arm, layer)
        print('far retrieval', arm, recall[arm]['correct'], '/', len(long),
              'pairs', recall[arm]['paired'], '/', recall[arm]['pairs'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(p) != value for p, value in sources.items()):
        raise ValueError('An input or the original individual changed during evaluation')
    store_json(args.output / 'result.json', {'revisions': revisions, 'far_recall': recall,
               'sources': {str(p): value for p, value in sources.items()}, 'individual_sha256': identity,
               'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'layer24', 'restaurant', 'cross_domain', 'output'):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())

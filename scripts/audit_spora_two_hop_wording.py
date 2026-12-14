"""Swap one evidence sentence at a time between old and new SPORA two-hop wording."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_two_hop_binding import (
    BUDGET, FILES, MODEL, POSITIONS, AutoTokenizer, check_code, digest, encode, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, reply, store_json, torch, using,
)


def materialize(old_reference, new_reference):
    old_cases = json.loads(old_reference.read_text(encoding='utf-8'))['cases']
    new_cases = json.loads(new_reference.read_text(encoding='utf-8'))['cases']
    old = {x['variant']: x for x in old_cases if x['task'] == 'chain' and x['length_band'] == 1}
    new = {i: next(x for x in new_cases if x['scenario'] == 'folder' and x['arrangement'] == 'far'
                   and x['variant'] == variant) for i, variant in enumerate(('original', 'swap_second'))}
    for variant, exact in old.items():
        first, second = exact, new[variant]
        original_history = first['history']
        replacement_history = [{'role': role, 'content': value} for role, value in second['history']]
        if (original_history[4:] != replacement_history[4:] or first['expected'] != second['value']
                or first['distractor'] != second['rival_value'] or len(original_history) != len(replacement_history)):
            raise ValueError('Wording audit sources disagree on facts or distractors')
        for reform_first, reform_second, reform_question in product((False, True), repeat=3):
            history = original_history.copy()
            if reform_first:
                history[0] = replacement_history[0]
            if reform_second:
                history[2] = replacement_history[2]
            yield {'variant': variant, 'wording': [reform_first, reform_second, reform_question],
                   'history': history, 'question': second['question'] if reform_question else first['question'],
                   'value': first['expected'], 'rival': first['distractor']}
        yield {'variant': variant, 'wording': 'new_with_replies', 'history': replacement_history,
               'question': second['question'], 'value': first['expected'], 'rival': first['distractor']}


@torch.inference_mode()
def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    inputs = (Path(__file__), Path('scripts/audit_spora_two_hop_binding.py'), args.checkpoint, args.old, args.new,
              *(MODEL / name for name in FILES), *(args.layer22 / name for name in ('attention.pt', 'comparison.json')))
    sources = {path: digest(path) for path in inputs}
    tests = list(materialize(args.old, args.new))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    for query in tests:
        question = {'role': 'user', 'content': query['question']}
        query['prompt'] = encode(tokenizer, [*query['history'], question])
        if len(query['prompt']) + BUDGET > POSITIONS:
            raise ValueError('Prompt exceeded position budget')
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    layers = load_recurrent_replacements(decoder, (args.layer22,), sources[args.checkpoint])
    if tuple(layers) != (22,):
        raise ValueError('Expected one layer at index 22')
    identity = frozen_digest(runtime.organism, runtime.state)
    torch.cuda.empty_cache()
    base.lm_head.to(base.device)
    results = []
    pairs = defaultdict(list)
    with using(layers, 'recurrent'):
        for sample in tests:
            generated = reply(decoder, tokenizer, sample['history'], sample['question'], device='cuda',
                              deepseek=True, limit=BUDGET, eos=[tokenizer.eos_token_id],
                              expected_prompt=sample['prompt'])
            ok = check_code(generated, sample['value'], sample['rival'])
            style = ''.join('1' if value else '0' for value in sample['wording']) if isinstance(sample['wording'], list) else sample['wording']
            pairs[style].append(ok)
            results.append({'case': {k: v for k, v in sample.items() if k != 'prompt'}, 'result': generated, 'passed': ok})
            print('wording', style, sample['variant'], generated['answer'], ok, flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(p) != val for p, val in sources.items()):
        raise ValueError('A verified input or individual changed during evaluation')
    store_json(args.output / 'result.json', {'results': results,
               'pairs': {style: {'pass': sum(rows), 'n': len(rows), 'both': all(rows)} for style, rows in pairs.items()},
               'sources': {str(path): value for path, value in sources.items()}, 'individual_sha256': identity,
               'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'old', 'new', 'output'):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())

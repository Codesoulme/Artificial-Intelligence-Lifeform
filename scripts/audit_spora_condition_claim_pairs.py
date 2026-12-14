"""Compare paired evidence judgments on original and recurrent DeepSeek."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_layer24_opening_window import (
    FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, store_json, torch, using,
)
from scripts.train_spora_latent_readout import prompt_ids


ABSENT = '（未提供报道）'


def probe(model, tokenizer, rows):
    ids = {choice: tokenizer.encode(choice, add_special_tokens=False) for choice in ('是', '否', 'A', 'B')}
    if any(len(token) != 1 for token in ids.values()):
        raise ValueError('All choices must tokenize to one token')

    def margin(question, positive, negative):
        tokens = prompt_ids(tokenizer, [], question)
        if len(tokens) > POSITIONS:
            raise ValueError('The evidence prompt exceeds the tested position range')
        input_ids = torch.tensor([tokens], device='cuda')
        logits = model(input_ids=input_ids, use_cache=True, logits_to_keep=1).logits[0, -1].float()
        return float(logits[ids[positive][0]] - logits[ids[negative][0]])

    def binary(text, claim):
        question = f'报道：{text}\n命题：{claim}。\n报道是否明确支持这个命题？请只回答是或否。'
        return margin(question, '是', '否')

    def choose(text, first, second):
        question = (f'报道：{text}\nA. {first}。\nB. {second}。\n'
                    '只依据这段报道，哪项说法有明确依据？请只回答 A 或 B。')
        return margin(question, 'A', 'B')

    details = []
    for row in rows:
        text, supported, contrast = (row[key] for key in ('passage', 'supported', 'contrast'))
        yes_no = [binary(text, claim) for claim in (supported, contrast)]
        yes_no_absent = [binary(ABSENT, claim) for claim in (supported, contrast)]
        choices = [choose(text, supported, contrast), -choose(text, contrast, supported)]
        choices_absent = [choose(ABSENT, supported, contrast), -choose(ABSENT, contrast, supported)]
        details.append({'source': row['source'], 'axis': row['axis'], 'yes_no': yes_no,
                        'yes_no_absent': yes_no_absent, 'choices': choices, 'choices_absent': choices_absent})
    return details


def summarize(details):
    counts = Counter(row['axis'] for row in details)
    hits = {metric: Counter() for metric in ('binary_both', 'binary_rank', 'binary_rank_no_text',
                                             'binary_rank_adjusted', 'choice_both', 'choice_both_no_text',
                                             'choice_both_adjusted')}
    false_positive = true_positive = 0
    for row in details:
        yes, no = row['yes_no']
        yes_absent, no_absent = row['yes_no_absent']
        false_positive += no > 0
        true_positive += yes > 0
        measurements = {'binary_both': yes > 0 and no < 0, 'binary_rank': yes > no,
                        'binary_rank_no_text': yes_absent > no_absent,
                        'binary_rank_adjusted': yes - yes_absent > no - no_absent,
                        'choice_both': all(value > 0 for value in row['choices']),
                        'choice_both_no_text': all(value > 0 for value in row['choices_absent']),
                        'choice_both_adjusted': all(value > absent for value, absent in
                                                    zip(row['choices'], row['choices_absent'], strict=True))}
        for metric, passed in measurements.items():
            hits[metric][row['axis']] += passed
    return {'pairs': len(details), 'binary_true_positive': true_positive, 'binary_false_positive': false_positive,
            'correct': {metric: sum(correct.values()) for metric, correct in hits.items()},
            'by_axis': {axis: {'pairs': count, **{metric: correct[axis] for metric, correct in hits.items()}}
                        for axis, count in counts.items()}}


def main(args):
    start = perf_counter()
    torch.set_num_threads(2)
    rows = json.loads(args.pairs.read_text(encoding='utf-8'))
    if (not rows or len({row['source'] for row in rows}) != len(rows)
            or any(row['supported'] == row['contrast'] for row in rows)):
        raise ValueError('Expected one distinct contrast per source announcement')
    model_files = (args.checkpoint, *(MODEL / name for name in FILES),
                   *(args.layer22 / name for name in ('comparison.json', 'attention.pt')))
    sources = {path: digest(path) for path in (args.pairs, Path(__file__), *model_files)}
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    base.lm_head.to(base.device)
    rotary = base.model.rotary_emb
    with torch.inference_mode():
        original = probe(base, tokenizer, rows)
    summary = {'original': summarize(original)}
    store_json(args.output / 'original.json', original)
    print('original', summary['original'], flush=True)

    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    candidates = load_recurrent_replacements(decoder, (args.layer22,), sources[args.checkpoint])
    if tuple(candidates) != (22,):
        raise ValueError('Expected the layer-22 candidate')
    identity = frozen_digest(runtime.organism, runtime.state)
    with torch.inference_mode():
        for mode in ('parent', 'recurrent'):
            with using(candidates, mode):
                details = probe(decoder, tokenizer, rows)
            summary[mode] = summarize(details)
            store_json(args.output / f'{mode}.json', details)
            print(mode, summary[mode], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('The individual or an input changed')
    store_json(args.output / 'result.json', {'summary': summary, 'individual_sha256': identity,
               'sources': {str(path): sha for path, sha in sources.items()}, 'seconds': perf_counter() - start,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'pairs', 'output'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())

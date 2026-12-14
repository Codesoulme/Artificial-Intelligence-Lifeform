"""Separate the first answer token from the next four queries in layer 24."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_layer24_decode_phases import divergence_probe, restore_phase
from scripts.audit_spora_layer24_history_holdout import ORDERS
from scripts.audit_spora_layer24_opening_window import (
    BUDGET, EARLY, FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions,
    frozen_digest, grade, improvements, load_full_streamed, load_integrated_runtime,
    load_recurrent_replacements, reply, revision_metrics, store_json, torch, using,
)
from scripts.audit_spora_field_evidence_distance import prepare


REFERENCES = {'layer22': 'layer22', 'layers22_24': 'recurrent', 'opening_four': 'dense_opening'}
PHASES = ('prompt_end', 'prompt_and_opening')


def prepare_trials(tokenizer, case_file, references):
    if case_file['orders'] != {name: list(order) for name, order in ORDERS.items()}:
        raise ValueError('The reference uses different evidence placements')
    cases = case_file['cases']
    schedules = prepare(tokenizer, cases, ORDERS)
    if [[len(item[-1]) for item in items] for items in schedules] != case_file['prompt_lengths']:
        raise ValueError('The reference and current prompts differ in length')
    prepared = []
    for index, (case, items) in enumerate(zip(cases, schedules, strict=True)):
        archived = {name: rows[index] for name, rows in references.items()}
        if any(row['case'] != case or set(row['outputs']) != set(ORDERS) for row in archived.values()):
            raise ValueError('The reference uses different cases or placements')
        trials = []
        for order, history, question, ids in items:
            outcomes = {name: row['outputs'][order] for name, row in archived.items()}
            if any(row['prompt_tokens'] != len(ids) or row['score'] != grade(row, case)
                   for row in outcomes.values()):
                raise ValueError('An archived prompt or scoring rule changed')
            tokens = {name: outcome['token_ids'] for name, outcome in outcomes.items()}
            fork = next((i for i, pair in enumerate(zip_longest(tokens['layer22'], tokens['layers22_24']))
                         if pair[0] != pair[1]), None)
            if fork is not None and fork >= min(len(tokens['layer22']), len(tokens['layers22_24'])):
                fork = None
            hard = outcomes['layer22']['score']['passed'] and not outcomes['opening_four']['score']['passed']
            if hard and fork is None:
                raise ValueError('Expected a measurable shared-prefix divergence')
            rendered = tokenizer.apply_chat_template([*history, {'role': 'user', 'content': question}],
                                                     tokenize=False, add_generation_prompt=True) + '</think>\n\n'
            encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
            offset = rendered.rfind(question)
            if encoded['input_ids'] != ids or offset < 0:
                raise ValueError('Could not align the final user question')
            boundary = next(i for i, (_, end) in enumerate(encoded['offset_mapping']) if end > offset)
            trials.append({'case': case, 'order': order, 'history': history, 'question': question,
                           'ids': ids, 'variant': 'original', 'fork': fork, 'boundary': boundary,
                           'hard': hard, 'tokens': tokens})
        prepared.append(trials)
    return prepared


def run_trial(decoder, tokenizer, layer, trial, arm, *, measure=False):
    with restore_phase(decoder, tokenizer, layer, trial, arm) as visited:
        answer = reply(decoder, tokenizer, trial['history'], trial['question'], device='cuda',
                       deepseek=True, limit=BUDGET, eos=[tokenizer.eos_token_id],
                       expected_prompt=trial['ids'])
    if arm in trial['tokens'] and trial['tokens'][arm] != answer['token_ids']:
        raise ValueError(f'Archived generation changed for {arm}, {trial["case"]["dialogue"]}, {trial["order"]}')
    starting_at = len(trial['ids']) - 1
    if arm in PHASES or arm == 'opening_four':
        left = starting_at + (arm == 'opening_four')
        right = starting_at + (1 if arm == 'prompt_end' else 1 + min(EARLY, len(answer['token_ids']) - 1))
        if not answer['token_ids'] or visited != list(range(left, right)):
            raise ValueError(f'{arm} restored the wrong causal query positions')
    probe = divergence_probe(decoder, tokenizer, trial, trial['tokens'], layer, arm) if measure else None
    return {**answer, 'score': grade(answer, trial['case']), 'restored_queries': visited, 'divergence': probe}


@torch.inference_mode()
def main(args):
    started = perf_counter()
    torch.set_num_threads(2)
    model_files = (args.checkpoint, *(MODEL / name for name in FILES),
                   *(folder / name for folder in (args.layer22, args.layer24)
                     for name in ('attention.pt', 'comparison.json')))
    files = (*model_files, Path(__file__),
             *(Path('scripts') / name for name in ('audit_spora_layer24_decode_phases.py',
                 'audit_spora_layer24_revision_trace.py', 'audit_spora_field_evidence_distance.py')),
             *(args.reference / f'{name}.json' for name in ('result', 'cases', *REFERENCES.values())))
    sources = {path: digest(path) for path in files}
    previous = json.loads((args.reference / 'result.json').read_text(encoding='utf-8'))
    pinned = {Path(path).resolve(): sha for path, sha in previous['sources'].items()}
    if any(pinned.get(path.resolve()) != sources[path] for path in model_files):
        raise ValueError('Archived phases used different model weights')
    cases = json.loads((args.reference / 'cases.json').read_text(encoding='utf-8'))
    references = {name: json.loads((args.reference / f'{file}.json').read_text(encoding='utf-8'))['rows']
                  for name, file in REFERENCES.items()}
    if any(revision_metrics(rows) != previous['summary'][REFERENCES[name]] for name, rows in references.items()):
        raise ValueError('Evaluation summary disagrees with the archived rows')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    prepared = prepare_trials(tokenizer, cases, references)
    hard = [trial for trials in prepared for trial in trials if trial['hard']]
    if not hard:
        raise ValueError('The archived panel contains no damage from the second recurrent layer')
    args.output.mkdir(parents=True, exist_ok=False)
    print('Targeted divergences:', [(trial['case']['dialogue'], trial['order'], trial['fork']) for trial in hard],
          flush=True)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    layers = load_recurrent_replacements(decoder, (args.layer22, args.layer24), sources[args.checkpoint])
    if tuple(layers) != (22, 24):
        raise ValueError('Expected the audited layer-22 and layer-24 layout')
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != previous['individual_sha256']:
        raise ValueError('The reference used another individual')
    layer = layers[24][1]
    base.lm_head.to(base.device)
    torch.cuda.empty_cache()
    diagnostics = {}
    for arm in (*REFERENCES, 'exact_answer'):
        configured = {22: layers[22]} if arm == 'layer22' else layers
        with using(configured, 'recurrent'):
            diagnostics[arm] = [
                {'dialogue': trial['case']['dialogue'], 'order': trial['order'],
                 **run_trial(decoder, tokenizer, layer, trial, arm, measure=True)} for trial in hard]
    rows_by_phase = {}
    with using(layers, 'recurrent'):
        for arm in PHASES:
            rows = []
            for trials in prepared:
                outputs = {trial['order']: run_trial(decoder, tokenizer, layer, trial, arm, measure=trial['hard'])
                           for trial in trials}
                rows.append({'case': trials[0]['case'], 'outputs': outputs})
            rows_by_phase[arm] = rows
            store_json(args.output / f'{arm}.json', {'rows': rows, 'summary': revision_metrics(rows)})
            print(arm, revision_metrics(rows)['total'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('A protected source file or the original individual changed')
    store_json(args.output / 'result.json', {
        'summary': {**{name: revision_metrics(rows) for name, rows in references.items()},
                    **{name: revision_metrics(rows) for name, rows in rows_by_phase.items()}},
        'diagnostics': diagnostics,
        'vs_layer22': {name: improvements(references['layer22'], rows) for name, rows in rows_by_phase.items()},
        'vs_opening_four': {name: improvements(references['opening_four'], rows)
                            for name, rows in rows_by_phase.items()},
        'individual_sha256': identity, 'sources': {str(path): sha for path, sha in sources.items()},
        'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'layer24', 'reference', 'output'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())

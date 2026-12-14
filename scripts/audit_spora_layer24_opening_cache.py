"""Exercise the native opening read on the archived Chinese revision panel."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_layer24_first_token import prepare_trials
from scripts.audit_spora_layer24_opening_window import (
    BUDGET, FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions, frozen_digest,
    grade, improvements, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    reply, revision_metrics, store_json, torch, using,
)
from spora.research_opening_exact_attention import DECODE_STEPS, OLDER, RECENT, OpeningExactAttention


def generate(decoder, tokenizer, candidate, trial):
    trace = []

    def observe(module, _args, kwargs, _output):
        cache = kwargs['past_key_values'].layers[module.source.layer_idx]
        count = 0 if cache.exact is None else cache.exact[0].shape[-2]
        resident = 0 if cache.exact is None else sum(t.untyped_storage().nbytes() for t in cache.exact)
        if cache.exact is not None and any(t.untyped_storage().nbytes() != t.numel() * t.element_size()
                                           for t in cache.exact):
            raise ValueError('The exact branch owns storage larger than its admitted keys')
        trace.append({'positions': count, 'resident_bytes': resident, 'peak_positions': cache.peak_exact_positions})

    hook = candidate.register_forward_hook(observe, with_kwargs=True)
    try:
        answer = reply(decoder, tokenizer, trial['history'], trial['question'], device='cuda', deepseek=True,
                       limit=BUDGET, eos=[tokenizer.eos_token_id], expected_prompt=trial['ids'])
    finally:
        hook.remove()
    saved = min(len(trial['ids']), RECENT + OLDER)
    expected = [saved + step if step < DECODE_STEPS else 0 for step in range(len(answer['token_ids']))]
    if not expected or [row['positions'] for row in trace] != expected:
        raise ValueError('The exact history was not retained and released at the intended query positions')
    if max(row['peak_positions'] for row in trace) != min(saved + DECODE_STEPS, saved + len(trace) - 1):
        raise ValueError('The exact branch exceeded or missed its bounded position budget')
    return {**answer, 'score': grade(answer, trial['case']), 'exact_cache': trace}


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(2)
    model_files = (args.checkpoint, *(MODEL / name for name in FILES),
                   *(directory / name for directory in (args.layer22, args.layer24)
                     for name in ('attention.pt', 'comparison.json')))
    reference = {name: args.reference / f'{name}.json' for name in ('cases', 'layer22', 'recurrent', 'dense_opening')}
    files = (*model_files, *reference.values(), Path(__file__), args.phase / 'result.json',
             args.phase / 'prompt_and_opening.json', Path('spora/research_opening_exact_attention.py'),
             Path('spora/research_recurrent_decode.py'), Path('scripts/audit_spora_layer24_first_token.py'))
    sources = {path: digest(path) for path in files}
    phase = json.loads((args.phase / 'result.json').read_text(encoding='utf-8'))
    pinned = {Path(path).resolve(): sha for path, sha in phase['sources'].items()}
    if any(pinned.get(path.resolve()) != sources[path] for path in (*model_files, *reference.values())):
        raise ValueError('The diagnostic used different data or weights')
    archived = {name: json.loads(path.read_text(encoding='utf-8')) for name, path in reference.items()}
    dense = json.loads((args.phase / 'prompt_and_opening.json').read_text(encoding='utf-8'))['rows']
    if revision_metrics(dense) != phase['summary']['prompt_and_opening']:
        raise ValueError('The archived dense-window rows do not match the diagnostic summary')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    prepared = prepare_trials(tokenizer, archived['cases'], {
        'layer22': archived['layer22']['rows'], 'layers22_24': archived['recurrent']['rows'],
        'opening_four': archived['dense_opening']['rows'],
    })
    args.output.mkdir(parents=True, exist_ok=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    replacements = load_recurrent_replacements(decoder, (args.layer22, args.layer24), sources[args.checkpoint])
    if tuple(replacements) != (22, 24):
        raise ValueError('Expected the audited layer-22 and layer-24 layout')
    block, original = replacements[24]
    candidate = OpeningExactAttention(original.source, original.core, include_far=original.include_far,
                                      history_projection=original.history_projection).eval()
    replacements[24] = (block, candidate)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != phase['individual_sha256']:
        raise ValueError('The reference used another individual')
    base.lm_head.to(base.device)
    torch.cuda.empty_cache()
    rows = []
    with using(replacements, 'recurrent'):
        for trials in prepared:
            outputs = {trial['order']: generate(decoder, tokenizer, candidate, trial) for trial in trials}
            rows.append({'case': trials[0]['case'], 'outputs': outputs})
            print(trials[0]['case']['dialogue'], sum(item['score']['passed'] for item in outputs.values()),
                  f'/{len(outputs)}', flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('A protected source or the original individual changed')
    store_json(args.output / 'result.json', {
        'rows': rows, 'summary': revision_metrics(rows),
        'vs_dense_window': improvements(dense, rows), 'vs_layer22': improvements(archived['layer22']['rows'], rows),
        'individual_sha256': identity, 'sources': {str(path): sha for path, sha in sources.items()},
        'seconds': perf_counter() - start, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'layer24', 'reference', 'phase', 'output'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())

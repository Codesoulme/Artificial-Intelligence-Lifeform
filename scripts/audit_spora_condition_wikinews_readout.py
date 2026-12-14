"""Check addressed condition readers on manually reviewed public Chinese quotations."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from opencc import OpenCC

from scripts.audit_spora_condition_contrasts import encode_views
from scripts.audit_spora_condition_flow import head_probabilities
from scripts.audit_spora_layer24_opening_window import (
    FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, store_json, torch, using,
)
from scripts.train_spora_latent_readout import prompt_ids
from spora.research_condition_flow import NO_UPDATE, ScopedConditionReadout
from spora.research_evidence_qualification import Assessment


LABELS = {stage.name: int(stage) for stage in Assessment} | {'NO_UPDATE': NO_UPDATE}
PAIRS = (('first-show', 'all-three-shows'), ('college-board', 'legislative-approval'))


def reviewed(candidates, notes):
    extracted = {}
    for group in candidates['candidate_groups'].values():
        for row in group['samples']:
            extracted[row['revision'], row['text_sha256']] = row
    rows = []
    for entry in notes:
        found = [row for row in extracted.values() if row['revision'] == entry['revision']
                 and entry['anchor'] in row['text']]
        if len(found) != 1:
            raise ValueError(f'Expected one pinned source sentence for {entry["id"]}, found {len(found)}')
        original, = found
        if any(entry[term] not in original['text'] for term in ('object', 'field')):
            raise ValueError(f'The reviewed target changed in {entry["id"]}')
        rows.append({**original, **entry, 'label': LABELS[entry['label']], 'reference': entry['id']})
    known = {row['id']: row for row in rows}
    for first, second in PAIRS:
        if known[first]['text_sha256'] != known[second]['text_sha256'] or known[first]['label'] == known[second]['label']:
            raise ValueError('An addressed pair must share exact text and differ in label')
    convert = OpenCC('t2s').convert
    simplified = [{**row, **{key: convert(row[key]) for key in ('text', 'object', 'field', 'claim')}}
                  for row in rows]
    return {'original': rows, 'simplified': simplified}


def classifier_report(rows, logits):
    pred = logits.argmax(-1).tolist()
    expected = [row['label'] for row in rows]
    details = [{**row, 'prediction': label} for row, label in zip(rows, pred, strict=True)]
    counts = Counter(expected)
    hits = Counter(target for target, guess in zip(expected, pred, strict=True) if target == guess)
    paired = {row['id']: row['prediction'] == row['label'] for row in details}
    return {
        'correct': sum(hits.values()), 'total': len(details),
        'by_label': {name: [hits[value], counts[value]] for name, value in LABELS.items()},
        'false_permission': sum(target != int(Assessment.VERIFIED) and guess == int(Assessment.VERIFIED)
                                for target, guess in zip(expected, pred, strict=True)),
        'pairs_both_correct': sum(paired[first] and paired[second] for first, second in PAIRS),
        'rows': details,
    }


def claim_report(decoder, tokenizer, rows):
    """Measure yes/no first-token preference with and without the same source evidence."""
    yes, no = (tokenizer.encode(value, add_special_tokens=False) for value in ('是', '否'))
    if len(yes) != 1 or len(no) != 1:
        raise ValueError('The evidence probe needs comparable one-token choices')

    def margin(body, claim):
        text = f'原文：{body}\n命题：{claim}。\n原文是否明确支持这个命题？只回答是或否。'
        ids = prompt_ids(tokenizer, [], text)
        if len(ids) > POSITIONS:
            raise ValueError('The claim probe exceeds the position limit')
        token_ids = torch.tensor([ids], device=decoder.base.device)
        logits = decoder(input_ids=token_ids, use_cache=True, logits_to_keep=1).logits[0, -1].float()
        return float(logits[yes[0]] - logits[no[0]])

    details = []
    for row in rows:
        present = margin(row['text'], row['claim'])
        absent = margin('（没有提供原文）', row['claim'])
        details.append({'id': row['id'], 'verified': row['label'] == int(Assessment.VERIFIED),
                        'with_evidence': present, 'without_evidence': absent, 'difference': present - absent})
    by_id = {row['id']: row for row in details}
    to_score = ('with_evidence', 'without_evidence', 'difference')
    return {'rows': details, 'total': len(rows),
            'always_no_correct': sum(not row['verified'] for row in details),
            'correct': {field: sum((row[field] > 0) == row['verified'] for row in details) for field in to_score},
            'pairs_both_correct': {field: sum(all((by_id[key][field] > 0) == by_id[key]['verified']
                                                   for key in (first, second)) for first, second in PAIRS)
                                   for field in to_score}}


def main(args):
    start = perf_counter()
    torch.set_num_threads(2)
    notes = json.loads(args.notes.read_text(encoding='utf-8'))
    rows = reviewed(json.loads(args.candidates.read_text(encoding='utf-8')), notes)
    model_files = (args.checkpoint, *(MODEL / name for name in FILES),
                   *(args.layer22 / name for name in ('comparison.json', 'attention.pt')))
    prior_path = args.previous / 'result.json'
    contrast_path = args.contrasts / 'result.json'
    previous, contrasts = (json.loads(path.read_text(encoding='utf-8')) for path in (prior_path, contrast_path))
    weights = {'previous': args.previous / 'writer-factored.pt',
               **{view: args.contrasts / f'writer-{view}.pt' for view in ('full', 'neutral', 'span')}}
    paths = (*model_files, args.candidates, args.notes, prior_path, contrast_path, *weights.values(),
             Path(__file__), Path('scripts/audit_spora_condition_contrasts.py'),
             Path('spora/research_condition_flow.py'))
    sources = {path: digest(path) for path in paths}
    pinned = {Path(path).resolve(): sha for path, sha in contrasts['sources'].items()}
    if any(pinned.get(path.resolve()) != sources[path]
           for path in (*model_files, Path('scripts/audit_spora_condition_contrasts.py'),
                        Path('spora/research_condition_flow.py'))):
        raise ValueError('The model or contrast reader code changed')
    expected = {'previous': previous['factored_writer_sha256'], **contrasts['writer_hashes']}
    if any(sources[path] != expected[tag] for tag, path in weights.items()):
        raise ValueError('A saved reader weight changed')
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    candidates = load_recurrent_replacements(decoder, (args.layer22,), sources[args.checkpoint])
    if tuple(candidates) != (22,):
        raise ValueError('Expected the layer-22 candidate')
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != previous['individual_sha256'] or identity != contrasts['individual_sha256']:
        raise ValueError('The original individual changed')
    model.lm_head.to(model.device)
    results = {}
    with torch.inference_mode(), using(candidates, 'recurrent'):
        for variant, examples in rows.items():
            whole, span = encode_views(model, tokenizer, examples)
            neutral = encode_views(model, tokenizer, examples, neutral=True)
            inputs = {'previous': whole, 'full': whole, 'neutral': neutral, 'span': span}
            classified = {}
            for tag, path in weights.items():
                head = ScopedConditionReadout(inputs[tag].shape[-1], factored=True)
                head.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
                classified[tag] = classifier_report(examples, head_probabilities(head.eval(), inputs[tag]))
            claim = claim_report(decoder, tokenizer, examples)
            store_json(args.output / f'{variant}.json', {'classifiers': classified, 'claim': claim})
            metrics = {tag: {key: value for key, value in data.items() if key != 'rows'}
                       for tag, data in classified.items()}
            results[variant] = {'classifiers': metrics, 'claim': {k: v for k, v in claim.items() if k != 'rows'}}
            print(variant, {tag: (data['correct'], data['false_permission'], data['pairs_both_correct'])
                            for tag, data in metrics.items()}, claim['correct'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('The frozen individual or an input changed')
    store_json(args.output / 'result.json', {
        'summary': results, 'reviewed_rows': len(notes), 'articles': len({row['revision'] for row in notes}),
        'sources': {str(path): sha for path, sha in sources.items()}, 'individual_sha256': identity,
        'seconds': perf_counter() - start, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'previous', 'contrasts', 'candidates', 'notes', 'output'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())

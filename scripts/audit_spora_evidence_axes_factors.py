"""Replay a frozen evidence head on controlled changes to its training anchors.

This is an in-sample sensitivity diagnostic, not a held-out accuracy estimate.
Input examples supply candidates and reference labels. No memory is written.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace
import time

import torch

from scripts.train_spora_evidence_axes import ROOT, digest, prefix
from scripts.train_spora_event_set import base, local_model, FrozenTurnFeatures
from spora.research_evidence_axes import AXES, EvidenceAxes


def main(args):
    started = time.perf_counter()
    source = args.source.resolve()
    data = args.data.resolve()
    output = args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs) or output.exists():
        raise ValueError('Output must be a new directory inside runs')
    old = json.loads((source / 'result.json').read_text(encoding='utf-8'))
    artifact = source / 'evidence_axes.pt'
    if digest(artifact) != old['weights_sha256']:
        raise ValueError('Saved head does not match the source report')
    # Enforce the same backbone, tokenizer and extraction code as the original run.
    for path, expected in old['source_sha256'].items():
        item = Path(path)
        if not item.is_file() or digest(item) != expected:
            raise ValueError(f'Original experiment input changed: {path}')
    cases = json.loads(data.read_text(encoding='utf-8'))['cases']
    if not cases or len({row['id'] for row in cases}) != len(cases):
        raise ValueError('Cases must have unique identifiers')
    anchors = {row['id']: row for row in old['cases']['train']}
    old_prefixes = json.loads((source / 'prefixes.json').read_text(encoding='utf-8'))
    if digest(source / 'prefixes.json') != old['prefixes_sha256']:
        raise ValueError('Original prefixes do not match their recorded digest')
    train_texts = {row['prefix'] for row in old_prefixes if row['split'] == 'train'}
    prepared = []
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    for row in cases:
        if row.get('anchor_id') not in anchors or row.get('factor') not in ('entity', 'paraphrase', 'source', 'attitude', 'opening', 'ending'):
            raise ValueError('Each case needs a training anchor and recognized factor')
        if not row.get('candidate') or not row.get('dialogue'):
            raise ValueError('Missing candidate or dialogue')
        if any(row.get(axis) not in labels for axis, labels in AXES.items()):
            raise ValueError('Invalid reference label')
        if any(t.get('role') not in ('usr', 'sys') or not isinstance(t.get('content'), str) for t in row['dialogue']):
            raise ValueError('Invalid turn')
        text, start = prefix(row)
        tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if len(text) > 1000 or len(tokens['input_ids']) > 2048:
            raise ValueError('Input exceeds the feature extractor limits')
        covered = {i for begin, end in tokens['offset_mapping'] for i in range(begin, end)}
        if any(i not in covered for i in range(start, len(text))):
            raise ValueError('Candidate character alignment failed')
        prepared.append((text, start))
    args_hash = digest(data)
    payload = torch.load(artifact, map_location='cpu', weights_only=True)
    if payload['axes'] != AXES:
        raise ValueError('Axis vocabulary differs from saved head')
    head = EvidenceAxes(payload['input_width'], payload['hidden'])
    head.load_state_dict(payload['state_dict'], strict=True)
    head.eval().requires_grad_(False)
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    settings = old['settings']
    vectors = []
    with local_model([Path(settings['checkpoint']), *(Path(p) for p in settings['layers'])]) as model:
        model.eval().requires_grad_(False)
        extractor = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer, depth=settings['feature_depth'], single_sequence=True)
        for index, (text, start) in enumerate(prepared, 1):
            with torch.inference_mode():
                value = extractor([text])[0].detach().cpu().float()
                if value.ndim != 2 or len(value) != len(text):
                    raise ValueError('Feature alignment failed')
                vector = torch.cat((value.mean(0), value[start:].mean(0), value[-1]))
            vectors.append(vector.clone())
            if index % 16 == 0 or index == len(prepared):
                print(f'Extracted {index}/{len(prepared)} diagnostic inputs', flush=True)
    with torch.inference_mode():
        logits = head(torch.stack(vectors))
        probs = {a: logits[a].softmax(-1).tolist() for a in AXES}
    counts = defaultdict(Counter)
    details = []
    for i, row in enumerate(cases):
        anchor = anchors[row['anchor_id']]
        prediction = {a: AXES[a][max(range(len(AXES[a])), key=lambda j: probs[a][i][j])] for a in AXES}
        target = {a: row[a] for a in AXES}
        oldtarget, oldpred = anchor['gold'], anchor['raw']
        factor = row['factor']
        c = counts[factor]
        c['cases'] += 1
        c['variant_exactly_seen_in_training'] += int(prepared[i][0] in train_texts)
        c['anchor_all_correct'] += int(oldpred == oldtarget)
        c['variant_all_correct'] += int(prediction == target)
        c['both_all_correct'] += int(oldpred == oldtarget and prediction == target)
        for axis in AXES:
            c[axis + '_anchor_correct'] += int(oldpred[axis] == oldtarget[axis])
            c[axis + '_variant_correct'] += int(prediction[axis] == target[axis])
            c[axis + '_both_correct'] += int(oldpred[axis] == oldtarget[axis] and prediction[axis] == target[axis])
            c[axis + '_label_changed'] += int(oldtarget[axis] != target[axis])
            c[axis + '_prediction_changed'] += int(oldpred[axis] != prediction[axis])
        details.append({'id': row['id'], 'anchor_id': row['anchor_id'], 'factor': factor,
                        'anchor_gold': oldtarget, 'anchor_prediction': oldpred,
                        'variant_gold': target, 'variant_prediction': prediction,
                        'variant_exactly_seen_in_training': prepared[i][0] in train_texts,
                        'variant_probabilities': {a: probs[a][i] for a in AXES}})
    if digest(data) != args_hash or digest(artifact) != old['weights_sha256']:
        raise RuntimeError('Data or head changed during replay')
    output.mkdir(parents=True, exist_ok=False)
    report = {'scope': 'Controlled perturbations of training anchors; supplied labels, no memory integration.',
              'source_result_sha256': digest(source / 'result.json'), 'head_sha256': digest(artifact),
              'audit_script_sha256': digest(Path(__file__)),
              'data_sha256': args_hash, 'data': str(data), 'source': str(source),
              'counts': {k: dict(v) for k, v in counts.items()}, 'cases': details,
              'wall_seconds': time.perf_counter() - started,
              'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
              'limitations': ['Training anchors were seen by the head; this is not a held-out evaluation.',
                              'Some transformed inputs may themselves exactly match training inputs; exact matches are counted.',
                              'Intervention validity and labels are supplied, not automatically established.',
                              'Raw predictions only; no calibration, automatic candidate extraction or memory writes.']}
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(output), 'counts': report['counts']}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())

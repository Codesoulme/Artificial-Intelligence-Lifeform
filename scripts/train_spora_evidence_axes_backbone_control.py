"""Paired frozen-feature backbone control for conditional evidence axes.

Invoke once per backbone in separate processes, with distinct new output
folders under runs. Nothing runs until this module is explicitly executed.
The default is one seed and 150 CPU head updates. Parent-only attribution is
not covered by this two-arm experiment.
"""
import argparse
from collections import Counter
import hashlib
import json
import platform
from pathlib import Path
from types import SimpleNamespace
import time

import torch
from torch.nn import functional as F

from scripts.train_spora_evidence_axes import ROOT, digest, load_cases, prefix, peak_process_bytes
from scripts.train_spora_axes_seed_factorial import tensor_hash
from scripts.train_spora_event_set import FrozenTurnFeatures, base, local_model
from spora.research_evidence_axes import AXES, EvidenceAxes, choose_threshold, evaluate, predictions
import transformers

DEFAULT_REFERENCE = ROOT / 'runs/research/evidence-axes-opening-augmentation-20261127-v1/result.json'


def json_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def read_reference(path):
    """Accept the original result or a factorial result embedding its settings."""
    doc = json.loads(path.read_text(encoding='utf-8'))
    outer = doc['settings']
    settings = outer.get('reference_settings', outer)
    required = ('data', 'checkpoint', 'layers', 'hidden', 'learning_rate',
                'batch_size', 'feature_depth', 'max_chars')
    if any(key not in settings for key in required):
        raise ValueError('Reference lacks required original settings')
    if settings['feature_depth'] != 23 or len(settings['layers']) != 2:
        raise ValueError('Expected depth 23 and two recurrent layer directories')
    data = Path(settings['data']).resolve()
    reference_hashes = doc.get('source_sha256', {})
    expected_data = doc.get('data_sha256') or reference_hashes.get(str(data))
    if not expected_data or digest(data) != expected_data:
        raise ValueError('Data is missing or differs from reference')
    return doc, settings, data, expected_data


def inventory(model):
    counts = Counter()
    for p in model.parameters():
        counts[(str(p.dtype), str(p.device), bool(p.requires_grad))] += p.numel()
    return [{'dtype': dtype, 'device': device, 'trainable': trainable, 'elements': count}
            for (dtype, device, trainable), count in sorted(counts.items())]


def sources(settings, reference, data):
    """Hash actual local source, model files and reference-bound candidate files."""
    model_dir = Path(base.MODEL).resolve()
    model_files = sorted(p for p in model_dir.rglob('*') if p.is_file())
    if not any(p.suffix == '.safetensors' for p in model_files):
        raise ValueError('Local base weights not found')
    candidate = [Path(settings['checkpoint']).resolve()]
    for directory in settings['layers']:
        candidate.extend(Path(directory).resolve() / name for name in ('attention.pt', 'comparison.json'))
    code = sorted([*ROOT.joinpath('scripts').glob('*.py'), *ROOT.joinpath('spora').glob('*.py')])
    paths = list(dict.fromkeys([reference, data, *model_files, *candidate, *code]))
    return {str(p): digest(p) for p in paths}


def check_reference_weights(doc, hashes, settings):
    known = doc.get('source_sha256', {})
    paths = [Path(settings['checkpoint']).resolve()]
    paths.extend(Path(d).resolve() / name for d in settings['layers']
                 for name in ('attention.pt', 'comparison.json'))
    paths.extend(p for p in Path(base.MODEL).resolve().rglob('*') if p.is_file())
    for path in paths:
        expected = known.get(str(path))
        if expected is None or hashes[str(path)] != expected:
            raise ValueError(f'Model input differs from reference or has no reference digest: {path}')


def metrics_and_cases(cases, partitions, targets, probabilities):
    calibration = partitions['calibration']
    thresholds = {a: choose_threshold(probabilities[a][calibration], targets[a][calibration]) for a in AXES}
    metrics, details = {}, {}
    for split, indices in partitions.items():
        rows = [cases[i] for i in indices]
        raw = {a: predictions(probabilities[a][indices], None) for a in AXES}
        calibrated = {a: predictions(probabilities[a][indices], thresholds[a]['threshold']) for a in AXES}
        metrics[split] = {'raw': evaluate(rows, raw), 'calibrated': evaluate(rows, calibrated)}
        details[split] = []
        for j, i in enumerate(indices):
            row = cases[i]
            details[split].append({
                'id': row['id'], 'family': row['family'],
                **{k: row[k] for k in ('pair_id', 'attitude_pair_id') if k in row},
                'gold': {a: row[a] for a in AXES},
                'probabilities': {a: probabilities[a][i].tolist() for a in AXES},
                'raw': {a: AXES[a][raw[a][j]] for a in AXES},
                'calibrated': {a: AXES[a][calibrated[a][j]] if isinstance(calibrated[a][j], int)
                               else calibrated[a][j] for a in AXES},
            })
    return thresholds, metrics, details


def compare_peer(report, peer_path):
    """Reject unmatched inputs, budgets or random trajectories before comparing."""
    peer = json.loads(peer_path.read_text(encoding='utf-8'))
    if {peer['backbone'], report['backbone']} != {'original', 'candidate'}:
        raise ValueError('Peer must use the other backbone')
    for key in ('data_sha256', 'input_content_sha256', 'case_order', 'feature_shape', 'counts'):
        if peer[key] != report[key]:
            raise ValueError(f'Peer mismatch: {key}')
    for key in ('seeds', 'steps', 'batch_size', 'hidden', 'learning_rate',
                'optimizer', 'feature_depth', 'pooling', 'max_chars', 'max_tokens', 'threads'):
        if peer['settings'][key] != report['settings'][key]:
            raise ValueError(f'Peer settings mismatch: {key}')
    # Different local code or model files must not silently pass as a paired run.
    if peer['source_sha256'] != report['source_sha256'] or peer['environment'] != report['environment']:
        raise ValueError('Peer source or environment differs')
    comparisons = []
    for other, current in zip(peer['runs'], report['runs'], strict=True):
        for key in ('init_seed', 'sample_seed', 'initial_state_sha256',
                    'sampling_trajectory_sha256', 'trainable_parameters', 'sample_exposures'):
            if other[key] != current[key]:
                raise ValueError(f'Peer run mismatch: {key}')
        splits = {}
        for split in ('train', 'calibration', 'dev'):
            left, right = other['cases'][split], current['cases'][split]
            rows = []
            for a, b in zip(left, right, strict=True):
                if a['id'] != b['id'] or a['gold'] != b['gold']:
                    raise ValueError('Peer cases or targets differ')
                rows.append({'id': a['id'],
                             'peer_raw': a['raw'], 'current_raw': b['raw'],
                             'peer_calibrated': a['calibrated'], 'current_calibrated': b['calibrated']})
            splits[split] = rows
        comparisons.append({'seed': current['init_seed'], 'cases': splits})
    return {'peer_result': str(peer_path), 'peer_result_sha256': digest(peer_path),
            'peer_backbone': peer['backbone'], 'paired_predictions': comparisons}


def main(args):
    start, cpu_start = time.perf_counter(), time.process_time()
    reference, output = args.reference.resolve(), args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs) or output.exists():
        raise ValueError('Output must be a new directory inside runs')
    if not torch.cuda.is_available():
        raise RuntimeError('The existing streamed backbone loader requires CUDA')
    doc, settings, data, data_hash = read_reference(reference)
    cases, counts = load_cases(data, 0)
    input_hashes = sources(settings, reference, data)
    check_reference_weights(doc, input_hashes, settings)
    torch.set_num_threads(args.threads)
    torch.cuda.reset_peak_memory_stats()
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    prepared, input_records = [], []
    for row in cases:
        text, begin = prefix(row)
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded['offset_mapping']
        if len(text) > settings['max_chars'] or len(encoded['input_ids']) > 2048:
            raise ValueError(f'Input exceeds limits: {row["id"]}')
        covered = {i for start, end in offsets for i in range(start, end)}
        if any(i not in covered for i in range(begin, len(text))):
            raise ValueError(f'Candidate character alignment failed: {row["id"]}')
        prepared.append((text, begin))
        input_records.append({'id': row['id'], 'split': row['split'], 'prefix': text,
                              'candidate_start': begin, 'input_ids': encoded['input_ids'],
                              'offset_mapping': offsets})
    if any(not text or begin >= len(text) for text, begin in prepared):
        raise ValueError('Empty text or candidate')
    extract_start = time.perf_counter()
    vectors, feature_dtypes = [], Counter()
    recurrent = None if args.backbone == 'original' else [Path(settings['checkpoint']),
                                                            *(Path(p) for p in settings['layers'])]
    with local_model(recurrent) as model:
        model.eval().requires_grad_(False)
        parameters = inventory(model)
        if any(item['trainable'] for item in parameters):
            raise RuntimeError('Backbone contains trainable parameters')
        model_info = {'parameter_inventory': parameters, 'device': str(model.device),
                      'model_type': model.config.model_type,
                      'attention_implementation': getattr(model.config, '_attn_implementation', None),
                      'rotary_module': type(model.model.rotary_emb).__name__,
                      'final_norm_module': type(model.model.norm).__name__,
                      'layer_types': [type(layer).__name__ for layer in model.model.layers],
                      'attention_types': [type(getattr(getattr(layer, 'layer', layer), 'self_attn', None)).__name__
                                          for layer in model.model.layers]}
        extract = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer,
                                     depth=settings['feature_depth'], single_sequence=True)
        for index, (text, begin) in enumerate(prepared, 1):
            with torch.inference_mode():
                value = extract([text])[0].detach().cpu()
                feature_dtypes[str(value.dtype)] += 1
                value = value.float()
                if value.ndim != 2 or len(value) != len(text) or not torch.isfinite(value).all():
                    raise ValueError(f'Invalid feature at input {index}')
                vector = torch.cat((value.mean(0), value[begin:].mean(0), value[-1]))
                if not torch.isfinite(vector).all():
                    raise ValueError(f'Nonfinite pooled feature at input {index}')
            vectors.append(vector.clone())
            if index % 32 == 0 or index == len(prepared):
                print(f'{args.backbone}: extracted {index}/{len(prepared)}', flush=True)
    del model, extract
    torch.cuda.empty_cache()
    x = torch.stack(vectors)
    extraction_seconds = time.perf_counter() - extract_start
    partitions = {s: [i for i, row in enumerate(cases) if row['split'] == s]
                  for s in ('train', 'calibration', 'dev')}
    targets = {a: torch.tensor([labels.index(row[a]) for row in cases]) for a, labels in AXES.items()}
    tr = partitions['train']
    output.mkdir(parents=True, exist_ok=False)
    input_path, features_path = output / 'inputs.json', output / 'frozen_features.pt'
    input_path.write_text(json.dumps(input_records, ensure_ascii=False, indent=2), encoding='utf-8')
    torch.save({'features': x, 'case_order': [row['id'] for row in cases],
                'data_sha256': data_hash, 'backbone': args.backbone}, features_path)
    seed_results = []
    for seed in args.seeds:
        # Separate generators are reset after all backbone loading and extraction.
        torch.manual_seed(seed)
        head = EvidenceAxes(x.shape[1], settings['hidden']).cpu()
        initial_hash = tensor_hash(head.state_dict())
        initial_path = output / f'head-initial-seed-{seed}.pt'
        torch.save(head.state_dict(), initial_path)
        trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(head.parameters(), lr=settings['learning_rate'])
        generator = torch.Generator(device='cpu').manual_seed(seed)
        trajectory, loss_history = [], []
        head.train()
        for step in range(args.steps):
            sampled = torch.randint(len(tr), (min(settings['batch_size'], len(tr)),), generator=generator)
            indices = [tr[i] for i in sampled.tolist()]
            trajectory.append(indices)
            logits = head(x[indices])
            losses = {a: F.cross_entropy(logits[a], targets[a][indices]) for a in AXES}
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite loss at step {step + 1}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_history.append({a: float(losses[a].detach()) for a in AXES})
        head.eval()
        with torch.no_grad():
            probabilities = {a: value.softmax(-1) for a, value in head(x).items()}
        thresholds, metrics, details = metrics_and_cases(cases, partitions, targets, probabilities)
        head_path = output / f'head-seed-{seed}-step-{args.steps}.pt'
        torch.save({'state_dict': head.state_dict(), 'axes': AXES, 'hidden': settings['hidden'],
                    'input_width': x.shape[1], 'thresholds': thresholds}, head_path)
        seed_results.append({'init_seed': seed, 'sample_seed': seed,
                             'initial_state_sha256': initial_hash,
                             'initial_file_sha256': digest(initial_path),
                             'sampling_trajectory_absolute_indices': trajectory,
                             'sampling_trajectory_sha256': json_hash(trajectory),
                             'trainable_parameters': trainable,
                             'sample_exposures': sum(map(len, trajectory)),
                             'loss_by_step': loss_history, 'thresholds': thresholds,
                             'metrics': metrics, 'cases': details,
                             'head_file': head_path.name, 'head_sha256': digest(head_path)})
    if any(digest(Path(path)) != expected for path, expected in input_hashes.items()):
        raise RuntimeError('A source or model input changed during execution; results are invalid')
    report = {
        'scope': 'Exploratory conditional synthetic classification; no personal memory writes.',
        'backbone': args.backbone, 'parent_control': 'not implemented; no isolated recurrent attribution',
        'reference': str(reference), 'data': str(data), 'data_sha256': data_hash,
        'source_sha256': input_hashes, 'counts': counts,
        'case_order': [row['id'] for row in cases],
        'input_content_sha256': json_hash(input_records), 'inputs_file_sha256': digest(input_path),
        'feature_tensor_sha256': tensor_hash({'features': x}), 'feature_file_sha256': digest(features_path),
        'feature_shape': list(x.shape), 'raw_character_feature_dtypes': dict(feature_dtypes),
        'pooled_feature_dtype': str(x.dtype), 'model': model_info,
        'settings': {'seeds': args.seeds, 'steps': args.steps, 'batch_size': settings['batch_size'],
                     'hidden': settings['hidden'], 'learning_rate': settings['learning_rate'],
                     'optimizer': 'torch.optim.AdamW defaults', 'feature_depth': settings['feature_depth'],
                     'pooling': ['all_characters_mean', 'candidate_mean', 'last_character'],
                     'max_chars': settings['max_chars'], 'max_tokens': 2048, 'threads': args.threads,
                     'head_dtype': 'torch.float32', 'reference_settings': settings},
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        'torch': torch.__version__, 'transformers': transformers.__version__,
                        'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name()},
        'runs': seed_results,
        'resources': {'wall_seconds': time.perf_counter() - start,
                      'extraction_including_model_load_seconds': extraction_seconds,
                      'process_cpu_seconds': time.process_time() - cpu_start,
                      'peak_process_working_set_bytes': peak_process_bytes(),
                      'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                      'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()},
        'limitations': [
            'Two separately trained heads measure readout under this fixed architecture and optimization budget.',
            'Original versus candidate includes parent checkpoint, position handling, recurrent replacements and numerical implementation; it cannot isolate any single cause.',
            'No parent-only arm or per-layer causal ablation is implemented.',
            'Synthetic labels and interventions lack independent semantic verification; development data were previously inspected.',
            'No candidate discovery, factual verification, natural-dialogue validation or personal memory integration.',
            'Seeds and hashes alone do not guarantee bitwise reproducibility across environments.',
            'Feature and input artifacts can encode the source text and should remain local.'
        ]}
    if args.peer_result:
        report['paired_comparison'] = compare_peer(report, args.peer_result.resolve())
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Completed {args.backbone}: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backbone', choices=('original', 'candidate'))
    parser.add_argument('output', type=Path, help='New directory under runs, distinct for each process')
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE,
                        help='Original result.json or factorial result.json with embedded reference_settings')
    parser.add_argument('--seeds', type=int, nargs='+', default=[17461])
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--peer-result', type=Path,
                        help='Result from the other process; require matched inputs, settings and seeds')
    args = parser.parse_args()
    if args.steps < 1 or args.threads < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Steps and threads must be positive; seeds must be unique')
    main(args)

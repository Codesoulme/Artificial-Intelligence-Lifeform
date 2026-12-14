"""Paired parent versus two-loop frozen-feature control.

Run explicitly with a new output directory under runs/research. This is an
exploratory synthetic classification experiment, not a dialogue capability test.
"""
import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter
import json
import platform
from pathlib import Path
from types import SimpleNamespace
import time

import torch
from torch.nn import functional as F

from scripts.train_spora_evidence_axes import ROOT, digest, load_cases, prefix, peak_process_bytes
from scripts.train_spora_axes_seed_factorial import tensor_hash
from scripts.train_spora_evidence_axes_backbone_control import inventory, json_hash, metrics_and_cases
from scripts.train_spora_event_set import FrozenTurnFeatures, base, local_model
from spora.research_evidence_axes import AXES, EvidenceAxes
import transformers

SOURCE = ROOT / 'runs/research/axes-backbone-candidate-150-v1'
SEEDS = (17461, 17462, 17463)
STEPS = (150, 300, 600)


def environment():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name()}


def verify_sources(hashes):
    for name, expected in hashes.items():
        path = Path(name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Candidate source missing or changed: {path}')


def numeric_delta(parent, candidate):
    if isinstance(parent, dict) and isinstance(candidate, dict):
        return {key: numeric_delta(parent[key], candidate[key]) for key in parent.keys() & candidate.keys()}
    if isinstance(parent, (int, float)) and not isinstance(parent, bool) and isinstance(candidate, (int, float)):
        return candidate - parent
    return None


def paired_cases(parent, candidate):
    result = {}
    for split in parent:
        counts = {mode: {axis: Counter() for axis in AXES} for mode in ('raw', 'calibrated')}
        rows = []
        for left, right in zip(parent[split], candidate[split], strict=True):
            if left['id'] != right['id'] or left['gold'] != right['gold']:
                raise ValueError('Paired cases or labels differ')
            for mode in counts:
                for axis in AXES:
                    a = left[mode][axis] == left['gold'][axis]
                    b = right[mode][axis] == right['gold'][axis]
                    counts[mode][axis][f'parent_{int(a)}_candidate_{int(b)}'] += 1
            rows.append({'id': left['id'], 'gold': left['gold'],
                         'parent_raw': left['raw'], 'candidate_raw': right['raw'],
                         'parent_calibrated': left['calibrated'],
                         'candidate_calibrated': right['calibrated']})
        result[split] = {'correctness_contingency': {m: {a: dict(c) for a, c in v.items()}
                                                      for m, v in counts.items()}, 'cases': rows}
    return result


def main(output):
    started, cpu_started = time.perf_counter(), time.process_time()
    output = output.resolve()
    root = (ROOT / 'runs/research').resolve()
    if output == root or not output.is_relative_to(root) or output.exists():
        raise ValueError('Output must be a new directory under runs/research')
    if not torch.cuda.is_available():
        raise RuntimeError('The streamed backbone loader requires CUDA')
    report_path, feature_path, inputs_path = (SOURCE / name for name in
                                               ('result.json', 'frozen_features.pt', 'inputs.json'))
    source_artifacts = {str(p): digest(p) for p in (report_path, feature_path, inputs_path)}
    old = json.loads(report_path.read_text(encoding='utf-8'))
    if old['backbone'] != 'candidate':
        raise ValueError('Expected candidate feature run')
    verify_sources(old['source_sha256'])
    if source_artifacts[str(feature_path)] != old['feature_file_sha256'] or source_artifacts[str(inputs_path)] != old['inputs_file_sha256']:
        raise ValueError('Candidate feature or inputs file digest differs')
    settings, reference = old['settings'], old['settings']['reference_settings']
    if (settings['feature_depth'] != 23 or reference['feature_depth'] != 23 or len(reference['layers']) != 2
            or settings['pooling'] != ['all_characters_mean', 'candidate_mean', 'last_character']
            or settings['optimizer'] != 'torch.optim.AdamW defaults' or settings['head_dtype'] != 'torch.float32'):
        raise ValueError('Unsupported candidate settings')
    current_environment = environment()
    if current_environment != old['environment']:
        raise ValueError('Environment differs from the cached candidate extraction')
    torch.set_num_threads(settings['threads'])
    torch.cuda.reset_peak_memory_stats()
    data = Path(old['data']).resolve()
    if str(data) != str(Path(reference['data']).resolve()) or digest(data) != old['data_sha256']:
        raise ValueError('Candidate data mismatch')
    cases, counts = load_cases(data, 0)
    order = [row['id'] for row in cases]
    if order != old['case_order'] or counts != old['counts'] or len(order) != len(set(order)):
        raise ValueError('Case order, identities or split counts changed')
    saved = torch.load(feature_path, map_location='cpu', weights_only=True)
    x_candidate = saved['features']
    if (saved['backbone'] != 'candidate' or saved['case_order'] != order
            or saved['data_sha256'] != old['data_sha256'] or list(x_candidate.shape) != old['feature_shape']
            or x_candidate.dtype != torch.float32 or not torch.isfinite(x_candidate).all()
            or tensor_hash({'features': x_candidate}) != old['feature_tensor_sha256']):
        raise ValueError('Candidate feature metadata or tensor mismatch')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    records, prepared = [], []
    for row in cases:
        text, begin = prefix(row)
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded['offset_mapping']
        covered = {i for start, end in offsets for i in range(start, end)}
        if (not text or begin >= len(text) or len(text) > settings['max_chars']
                or len(encoded['input_ids']) > settings['max_tokens']
                or any(i not in covered for i in range(begin, len(text)))):
            raise ValueError(f'Input or alignment invalid: {row["id"]}')
        prepared.append((text, begin))
        records.append({'id': row['id'], 'split': row['split'], 'prefix': text, 'candidate_start': begin,
                        'input_ids': encoded['input_ids'], 'offset_mapping': offsets})
    if json_hash(records) != old['input_content_sha256'] or json_hash(json.loads(inputs_path.read_text(encoding='utf-8'))) != old['input_content_sha256']:
        raise ValueError('Candidate input content, tokenization or order differs')
    extract_started = time.perf_counter()
    vectors, dtypes = [], Counter()
    recurrent = [Path(reference['checkpoint']), *(Path(p) for p in reference['layers'])]
    with local_model(recurrent, attention_mode='parent') as model:
        model.eval().requires_grad_(False)
        parameters = inventory(model)
        if any(item['trainable'] for item in parameters):
            raise RuntimeError('Backbone is not frozen')
        model_info = {'parameter_inventory': parameters, 'device': str(model.device),
                      'model_type': model.config.model_type,
                      'attention_implementation': getattr(model.config, '_attn_implementation', None),
                      'rotary_module': type(model.model.rotary_emb).__name__,
                      'final_norm_module': type(model.model.norm).__name__,
                      'layer_types': [type(layer).__name__ for layer in model.model.layers],
                      'attention_types': [type(getattr(getattr(layer, 'layer', layer), 'self_attn', None)).__name__
                                          for layer in model.model.layers]}
        previous = old['model']
        for key in ('device', 'model_type', 'attention_implementation', 'rotary_module', 'final_norm_module', 'layer_types'):
            if model_info[key] != previous[key]:
                raise ValueError(f'Parent model differs outside attention: {key}')
        # The original report's shallow inspection records NoneType for residual
        # wrappers. Inspect their actual carrier blocks for the parent arm.
        if model_info['attention_types'] != previous['attention_types']:
            raise ValueError('Unexpected shallow attention inventory')
        model_info['controlled_attention_types'] = {
            str(i): type(model.model.layers[i].base.self_attn).__name__ for i in (19, 22)}
        if set(model_info['controlled_attention_types'].values()) != {'SPORAFusedAttention'}:
            raise ValueError('Parent attention replacements unexpectedly installed')
        extract = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer, depth=23, single_sequence=True)
        for index, (text, begin) in enumerate(prepared, 1):
            with torch.inference_mode():
                value = extract([text])[0].detach().cpu()
                dtypes[str(value.dtype)] += 1
                value = value.float()
                if value.ndim != 2 or len(value) != len(text) or not torch.isfinite(value).all():
                    raise ValueError(f'Invalid parent feature at row {index}')
                vector = torch.cat((value.mean(0), value[begin:].mean(0), value[-1]))
                if not torch.isfinite(vector).all():
                    raise ValueError(f'Nonfinite parent pooled feature at row {index}')
                vectors.append(vector.clone())
            if index % 32 == 0 or index == len(prepared):
                print(f'Parent features: {index}/{len(prepared)}', flush=True)
    del extract, model
    torch.cuda.empty_cache()
    x_parent = torch.stack(vectors)
    if x_parent.shape != x_candidate.shape or dict(dtypes) != old['raw_character_feature_dtypes']:
        raise ValueError('Parent and candidate feature shapes or extraction dtypes differ')
    extraction_seconds = time.perf_counter() - extract_started
    partitions = {s: [i for i, row in enumerate(cases) if row['split'] == s]
                  for s in ('train', 'calibration', 'dev')}
    if any(not indices for indices in partitions.values()):
        raise ValueError('All splits must be nonempty')
    targets = {axis: torch.tensor([labels.index(row[axis]) for row in cases]) for axis, labels in AXES.items()}
    tr = partitions['train']
    output.mkdir(parents=True, exist_ok=False)
    parent_file = output / 'parent_frozen_features.pt'
    torch.save({'features': x_parent, 'case_order': order, 'data_sha256': old['data_sha256'],
                'backbone': 'parent', 'input_content_sha256': old['input_content_sha256']}, parent_file)
    runs = []
    for seed in SEEDS:
        arms = {}
        for name, x in (('parent', x_parent), ('candidate', x_candidate)):
            torch.manual_seed(seed)
            head = EvidenceAxes(x.shape[1], settings['hidden']).cpu()
            initial = tensor_hash(head.state_dict())
            count = sum(p.numel() for p in head.parameters() if p.requires_grad)
            optimizer = torch.optim.AdamW(head.parameters(), lr=settings['learning_rate'])
            generator = torch.Generator(device='cpu').manual_seed(seed)
            trajectory, snapshots, losses_history = [], [], []
            for step in range(1, max(STEPS) + 1):
                head.train()
                sampled = torch.randint(len(tr), (min(settings['batch_size'], len(tr)),), generator=generator)
                indices = [tr[i] for i in sampled.tolist()]
                trajectory.append(indices)
                logits = head(x[indices])
                losses = {a: F.cross_entropy(logits[a], targets[a][indices]) for a in AXES}
                loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise ValueError(f'Nonfinite loss: {name}, seed {seed}, step {step}')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses_history.append({a: float(losses[a].detach()) for a in AXES})
                if step in STEPS:
                    head.eval()
                    with torch.inference_mode():
                        probabilities = {a: v.softmax(-1) for a, v in head(x).items()}
                    thresholds, metrics, details = metrics_and_cases(cases, partitions, targets, probabilities)
                    path = output / f'{name}-seed-{seed}-step-{step}.pt'
                    torch.save({'state_dict': head.state_dict(), 'axes': AXES, 'hidden': settings['hidden'],
                                'input_width': x.shape[1], 'thresholds': thresholds}, path)
                    seen = Counter(i for batch in trajectory for i in batch)
                    snapshots.append({'step': step, 'metrics': metrics, 'cases': details, 'thresholds': thresholds,
                                      'head_file': path.name, 'head_sha256': digest(path),
                                      'head_state_sha256': tensor_hash(head.state_dict()),
                                      'trajectory_sha256': json_hash(trajectory),
                                      'sample_exposures': sum(seen.values()), 'unseen_training_rows': len(tr) - len(seen),
                                      'min_row_exposures': min(seen.get(i, 0) for i in tr),
                                      'max_row_exposures': max(seen.values())})
            arms[name] = {'initial_state_sha256': initial, 'trainable_parameters': count,
                          'sampling_trajectory_absolute_indices': trajectory,
                          'sampling_trajectory_sha256': json_hash(trajectory),
                          'loss_by_step': losses_history, 'snapshots': snapshots}
        left, right = arms['parent'], arms['candidate']
        for key in ('initial_state_sha256', 'trainable_parameters', 'sampling_trajectory_absolute_indices', 'sampling_trajectory_sha256'):
            if left[key] != right[key]:
                raise RuntimeError(f'Pairing failed for seed {seed}: {key}')
        comparisons = []
        for a, b in zip(left['snapshots'], right['snapshots'], strict=True):
            if a['step'] != b['step'] or a['trajectory_sha256'] != b['trajectory_sha256']:
                raise RuntimeError('Checkpoint sampling trajectories differ')
            comparisons.append({'step': a['step'], 'candidate_minus_parent': numeric_delta(a['metrics'], b['metrics']),
                                'paired_predictions': paired_cases(a['cases'], b['cases'])})
        runs.append({'seed': seed, 'init_seed': seed, 'sample_seed': seed,
                     'paired_initial_and_trajectory_verified': True, 'arms': arms, 'comparisons': comparisons})
        print(f'Completed paired heads for seed {seed}', flush=True)
    verify_sources(old['source_sha256'])
    if any(digest(Path(p)) != h for p, h in source_artifacts.items()):
        raise RuntimeError('Candidate artifacts changed during execution')
    result = {'scope': 'Exploratory conditional synthetic classification with paired frozen features.',
              'attribution': 'Parent and candidate share the integrated parent checkpoint and runtime; this comparison isolates the combined effect of the two recurrent attention replacements, conditional on the recorded extraction and readout setup. It does not distinguish individual layers or prove natural dialogue capability.',
              'limitations': ['Synthetic data and development cases were previously inspected.',
                              'Separate fitted heads and finite optimization budgets affect readout.',
                              'Cached candidate extraction was performed earlier; matching recorded settings and environment does not prove bitwise reproducibility or exclude unrecorded environmental differences.',
                              'No natural-dialogue, factual verification, or personal memory evaluation.'],
              'source_artifact_sha256': source_artifacts, 'source_sha256': old['source_sha256'],
              'script_sha256': digest(Path(__file__).resolve()), 'data_sha256': old['data_sha256'],
              'input_content_sha256': old['input_content_sha256'], 'case_order': order, 'counts': counts,
              'candidate_feature_tensor_sha256': tensor_hash({'features': x_candidate}),
              'parent_feature_tensor_sha256': tensor_hash({'features': x_parent}),
              'parent_feature_file_sha256': digest(parent_file), 'feature_shape': list(x_parent.shape),
              'parent_raw_feature_dtypes': dict(dtypes), 'parent_model': model_info,
              'candidate_model': old['model'], 'environment': current_environment,
              'settings': {'seeds': SEEDS, 'checkpoints': STEPS, 'candidate_settings': settings,
                           'parent_attention_mode': 'parent', 'candidate_attention_mode': 'recurrent',
                           'optimizer': 'torch.optim.AdamW defaults'}, 'runs': runs,
              'resources': {'wall_seconds': time.perf_counter() - started,
                            'extraction_including_model_load_seconds': extraction_seconds,
                            'process_cpu_seconds': time.process_time() - cpu_started,
                            'peak_process_working_set_bytes': peak_process_bytes(),
                            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                            'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()}}
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New directory under runs/research')
    main(parser.parse_args().output)

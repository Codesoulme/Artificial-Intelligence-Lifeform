"""Separate head initialization and sampling seeds on shared frozen features.

Exploratory synthetic diagnostics, not an independent acceptance test.
No personal memory, backbone, or previous checkpoint is modified.
"""
import argparse
import hashlib
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import time

import torch
from torch.nn import functional as F

from scripts.train_spora_evidence_axes import ROOT, digest, load_cases, prefix
from scripts.train_spora_event_set import FrozenTurnFeatures, base, local_model
from spora.research_evidence_axes import AXES, EvidenceAxes, evaluate


def tensor_hash(tensors):
    """Hash names, dtype, shape and contiguous tensor bytes in a stable order."""
    h = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        value = tensor.detach().cpu().contiguous()
        header = json.dumps([name, str(value.dtype), list(value.shape)], separators=(',', ':')).encode('utf8')
        h.update(len(header).to_bytes(8, 'big'))
        h.update(header)
        raw = value.numpy().tobytes()
        h.update(len(raw).to_bytes(8, 'big'))
        h.update(raw)
    return h.hexdigest()


def main(args):
    started = time.perf_counter()
    source = args.source.resolve()
    data = args.data.resolve()
    output = args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs) or output.exists():
        raise ValueError('Output must be a new directory inside runs')
    reference_path = source / 'result.json'
    reference_hash = digest(reference_path)
    old = json.loads(reference_path.read_text(encoding='utf8'))
    script_hash = digest(Path(__file__).resolve())
    cases, counts = load_cases(data, 0)
    settings = old['settings']
    if digest(data) != old['source_sha256'].get(str(data)):
        raise ValueError('Data differs from reference run')
    # Ensure feature extraction is the same as the original experiment.
    for path, expected in old['source_sha256'].items():
        item = Path(path)
        if not item.is_file() or digest(item) != expected:
            raise ValueError(f'Reference input changed: {path}')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    prepared = []
    for row in cases:
        text, start = prefix(row)
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if len(text) > settings['max_chars'] or len(encoded['input_ids']) > 2048:
            raise ValueError('Input exceeds feature extractor limit')
        covered = {i for begin, end in encoded['offset_mapping'] for i in range(begin, end)}
        if any(i not in covered for i in range(start, len(text))):
            raise ValueError('Candidate character alignment failed')
        prepared.append((text, start))
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    vectors = []
    with local_model([Path(settings['checkpoint']), *(Path(p) for p in settings['layers'])]) as model:
        model.eval().requires_grad_(False)
        extract = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer, depth=settings['feature_depth'], single_sequence=True)
        for i, (text, start) in enumerate(prepared, 1):
            with torch.inference_mode():
                value = extract([text])[0].detach().cpu().float()
                if value.ndim != 2 or len(value) != len(text):
                    raise ValueError('Feature alignment failed')
                vector = torch.cat((value.mean(0), value[start:].mean(0), value[-1]))
            vectors.append(vector.clone())
            if i % 32 == 0 or i == len(prepared):
                print(f'Extracted {i}/{len(prepared)} inputs', flush=True)
    del extract, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    x = torch.stack(vectors)
    partitions = {split: [i for i, row in enumerate(cases) if row['split'] == split]
                  for split in ('train', 'calibration', 'dev')}
    targets = {a: torch.tensor([labels.index(row[a]) for row in cases]) for a, labels in AXES.items()}
    tr = partitions['train']
    output.mkdir(parents=True, exist_ok=False)
    # Persist the frozen features locally so later head-only experiments need
    # not reload the GPU backbone. They may encode input content; keep in runs.
    feature_path = output / 'frozen_features.pt'
    torch.save({'features': x, 'case_order': [row['id'] for row in cases],
                'data_sha256': digest(data), 'reference_result_sha256': reference_hash}, feature_path)
    runs_out = []
    init_hashes, sample_hashes = {}, {}
    for init_seed, sample_seed in ((i, s) for i in (17461, 17463) for s in (17461, 17463)):
        torch.manual_seed(init_seed)
        head = EvidenceAxes(x.shape[1], settings['hidden']).cpu()
        initial_hash = tensor_hash(head.state_dict())
        if init_seed in init_hashes and init_hashes[init_seed] != initial_hash:
            raise RuntimeError('Initialization differs for the same seed')
        init_hashes[init_seed] = initial_hash
        optimizer = torch.optim.AdamW(head.parameters(), lr=settings['learning_rate'])
        generator = torch.Generator(device='cpu').manual_seed(sample_seed)
        trajectory = []
        counts_seen = Counter()
        snapshots = []
        for step in range(1, 301):
            sampled = torch.randint(len(tr), (settings['batch_size'],), generator=generator)
            absolute = [tr[i] for i in sampled.tolist()]
            counts_seen.update(absolute)
            trajectory.append(absolute)
            head.train()
            logits = head(x[absolute])
            losses = {a: F.cross_entropy(logits[a], targets[a][absolute]) for a in AXES}
            loss = sum(losses.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step in (150, 300):
                head.eval()
                with torch.inference_mode():
                    all_logits = head(x)
                metrics, details = {}, {}
                for split, indices in partitions.items():
                    predicted = {a: all_logits[a][indices].argmax(-1).tolist() for a in AXES}
                    metrics[split] = evaluate([cases[i] for i in indices], predicted)
                    probabilities = {a: all_logits[a][indices].softmax(-1).tolist() for a in AXES}
                    details[split] = [{'id': cases[i]['id'],
                                       'gold': {a: cases[i][a] for a in AXES},
                                       'predicted': {a: AXES[a][predicted[a][j]] for a in AXES},
                                       'probabilities': {a: probabilities[a][j] for a in AXES}}
                                      for j, i in enumerate(indices)]
                name = f'head-init-{init_seed}-sample-{sample_seed}-step-{step}.pt'
                torch.save({'state_dict': head.state_dict(), 'init_seed': init_seed, 'sample_seed': sample_seed, 'step': step,
                            'input_width': x.shape[1], 'hidden': settings['hidden'], 'axes': AXES}, output / name)
                snapshots.append({'step': step, 'loss_batch': {a: float(losses[a]) for a in AXES},
                                  'sample_exposures': sum(counts_seen.values()),
                                  'unseen_training_rows': len(tr) - len(counts_seen),
                                  'min_row_exposures': min(counts_seen.get(i, 0) for i in tr),
                                  'max_row_exposures': max(counts_seen.values()),
                                  'metrics': metrics, 'cases': details, 'weights': name, 'weights_sha256': digest(output / name)})
                print(f'Init {init_seed}, sample {sample_seed}, step {step}: train attitude {metrics["train"]["axes"]["attitude"]["correct"]}/{len(tr)}', flush=True)
        trajectory_bytes = json.dumps(trajectory, separators=(',', ':')).encode('utf8')
        trajectory_hash = hashlib.sha256(trajectory_bytes).hexdigest()
        if sample_seed in sample_hashes and sample_hashes[sample_seed] != trajectory_hash:
            raise RuntimeError('Sampling differs for the same seed')
        sample_hashes[sample_seed] = trajectory_hash
        runs_out.append({'init_seed': init_seed, 'sample_seed': sample_seed,
                         'initial_state_sha256': initial_hash,
                         'sampling_trajectory_sha256': trajectory_hash,
                         'sampling_trajectory_absolute_indices': trajectory, 'snapshots': snapshots})
    for path, expected in old['source_sha256'].items():
        item = Path(path)
        if not item.is_file() or digest(item) != expected:
            raise RuntimeError(f'Reference input changed during experiment: {path}')
    if digest(reference_path) != reference_hash or digest(Path(__file__).resolve()) != script_hash:
        raise RuntimeError('Reference result or experiment script changed during experiment')
    report = {'scope': 'Exploratory synthetic conditional classification; no natural memory writes.',
              'reference_result_sha256': reference_hash, 'source_sha256': old['source_sha256'],
              'data_sha256': digest(data), 'script_sha256': script_hash,
              'feature_tensor_sha256': tensor_hash({'features': x}),
              'feature_file_sha256': digest(feature_path),
              'feature_shape': list(x.shape), 'counts': counts,
              'case_order': [row['id'] for row in cases],
              'settings': {'init_seeds': [17461, 17463], 'sample_seeds': [17461, 17463],
                           'checkpoints': [150, 300], 'batch_size': settings['batch_size'],
                           'learning_rate': settings['learning_rate'], 'hidden': settings['hidden'],
                           'feature_depth': settings['feature_depth'], 'source': str(source), 'data': str(data),
                           'reference_settings': settings, 'optimizer': 'torch.optim.AdamW defaults',
                           'torch_version': torch.__version__, 'threads': 2,
                           'sampling_hash_format': 'SHA-256 of UTF-8 compact JSON array of batches of zero-based absolute case indices',
                           'tensor_hash_format': 'sorted tensor names; 8-byte big-endian length plus UTF-8 compact JSON [name,dtype,shape], then 8-byte length plus contiguous native tensor bytes'},
              'runs': runs_out, 'wall_seconds': time.perf_counter() - started,
              'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
              'limitations': ['Two levels per factor, one trajectory per combination; no uncertainty estimate or broad seed generalization.',
                              'Development and calibration data were used in prior diagnostics; no independent acceptance set.',
                              'Raw argmax metrics only; calibration is a split, not threshold fitting.',
                              'No candidate extraction, natural dialogue validation, or personal memory integration.',
                              'Identical seeds and hashes do not guarantee reproducibility across software or hardware versions.']}
    config_bytes = json.dumps(report['settings'], ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf8')
    report['settings_sha256'] = hashlib.sha256(config_bytes).hexdigest()
    report['settings_hash_format'] = 'SHA-256 of UTF-8 JSON settings, sorted keys, compact separators, Unicode unescaped'
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'Completed {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Original evidence-axis source run with result.json')
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path, help='New directory under runs')
    main(parser.parse_args())

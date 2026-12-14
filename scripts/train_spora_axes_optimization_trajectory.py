"""Measure frozen-feature head optimization over steps and random seeds.

Exploratory synthetic diagnostics, not an independent acceptance test.
No personal memory, backbone, or previous checkpoint is modified.
"""
import argparse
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


def main(args):
    started = time.perf_counter()
    source = args.source.resolve()
    data = args.data.resolve()
    output = args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs) or output.exists():
        raise ValueError('Output must be a new directory inside runs')
    old = json.loads((source / 'result.json').read_text(encoding='utf8'))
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
    runs_out = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        head = EvidenceAxes(x.shape[1], settings['hidden']).cpu()
        optimizer = torch.optim.AdamW(head.parameters(), lr=settings['learning_rate'])
        generator = torch.Generator(device='cpu').manual_seed(seed)
        counts_seen = Counter()
        snapshots = []
        for step in range(1, args.steps + 1):
            sampled = torch.randint(len(tr), (settings['batch_size'],), generator=generator)
            absolute = [tr[i] for i in sampled.tolist()]
            counts_seen.update(absolute)
            head.train()
            logits = head(x[absolute])
            losses = {a: F.cross_entropy(logits[a], targets[a][absolute]) for a in AXES}
            loss = sum(losses.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step in args.checkpoints:
                head.eval()
                with torch.inference_mode():
                    all_logits = head(x)
                metrics = {}
                for split, indices in partitions.items():
                    predicted = {a: all_logits[a][indices].argmax(-1).tolist() for a in AXES}
                    metrics[split] = evaluate([cases[i] for i in indices], predicted)
                name = f'head-seed-{seed}-step-{step}.pt'
                torch.save({'state_dict': head.state_dict(), 'seed': seed, 'step': step,
                            'input_width': x.shape[1], 'hidden': settings['hidden'], 'axes': AXES}, output / name)
                snapshots.append({'step': step, 'loss_batch': {a: float(losses[a]) for a in AXES},
                                  'sample_exposures': sum(counts_seen.values()),
                                  'unseen_training_rows': len(tr) - len(counts_seen),
                                  'min_row_exposures': min(counts_seen.get(i, 0) for i in tr),
                                  'max_row_exposures': max(counts_seen.values()),
                                  'metrics': metrics, 'weights': name, 'weights_sha256': digest(output / name)})
                print(f'Seed {seed}, step {step}: train attitude {metrics["train"]["axes"]["attitude"]["correct"]}/{len(tr)}', flush=True)
        runs_out.append({'seed': seed, 'snapshots': snapshots})
    if digest(data) != old['source_sha256'][str(data)]:
        raise RuntimeError('Dataset changed during experiment')
    report = {'scope': 'Synthetic conditional classification; multiple seeds/step checkpoints, frozen features.',
              'reference_result_sha256': digest(source / 'result.json'), 'data_sha256': digest(data),
              'script_sha256': digest(Path(__file__)), 'counts': counts,
              'settings': {'seeds': args.seeds, 'checkpoints': args.checkpoints, 'batch_size': settings['batch_size'],
                           'learning_rate': settings['learning_rate'], 'hidden': settings['hidden'],
                           'feature_depth': settings['feature_depth'], 'source': str(source), 'data': str(data)},
              'runs': runs_out, 'wall_seconds': time.perf_counter() - started,
              'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
              'limitations': ['All heads have independent parameters; shared frozen input does not create trainable-parameter gradient conflict.',
                              'The current data and development set were used in prior diagnostics; results are exploratory.',
                              'No candidate extraction, threshold calibration, personal memory integration or natural-dialogue validation.',
                              'Seeds are reset immediately before head initialization; prior run initialization may differ.']}
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'Completed {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[17461, 17462, 17463])
    parser.add_argument('--checkpoints', type=int, nargs='+', default=[150, 300, 600])
    args = parser.parse_args()
    if not args.checkpoints or min(args.checkpoints) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Checkpoints must be positive and seeds unique')
    args.checkpoints = sorted(set(args.checkpoints))
    args.steps = max(args.checkpoints)
    main(args)

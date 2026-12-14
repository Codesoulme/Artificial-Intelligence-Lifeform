"""Conditional synthetic evidence-axis research; no candidate discovery or memory writes.

Run as a module from the repository root. Input labels are used only as targets.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from scripts.train_spora_event_set import base, local_model, FrozenTurnFeatures
from spora.research_evidence_axes import AXES, EvidenceAxes, choose_threshold, evaluate, predictions, train

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / 'runs/spora-composition-late-gates-20-23-24-v1/candidate.pt'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def load_cases(path, max_cases):
    document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(document, dict) or not isinstance(document.get('cases'), list):
        raise ValueError('Input must be an object with a cases list')
    cases, families, pairs, identifiers = document['cases'], {}, {}, set()
    counts = Counter()
    for row in cases:
        if not isinstance(row, dict):
            raise ValueError('Each case must be an object')
        for field in ('id', 'family', 'split', 'candidate'):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f'{field} must be a nonempty string')
        if row['id'] in identifiers:
            raise ValueError('Duplicate case id')
        identifiers.add(row['id'])
        split, family = row['split'], row['family']
        if split not in ('train', 'calibration', 'dev'):
            raise ValueError('Invalid split')
        if families.setdefault(family, split) != split:
            raise ValueError(f'Family crosses splits: {family}')
        for field in ('pair_id', 'attitude_pair_id'):
            if field not in row:
                continue
            pair = row[field]
            if not isinstance(pair, str) or not pair.strip():
                raise ValueError(f'{field} must be a nonempty string when present')
            if pairs.setdefault((field, pair), (family, split)) != (family, split):
                raise ValueError(f'{field} crosses family or split: {pair}')
        for axis, labels in AXES.items():
            if row.get(axis) not in labels:
                raise ValueError(f'Invalid {axis} label')
        dialogue = row.get('dialogue')
        if not isinstance(dialogue, list) or not dialogue:
            raise ValueError('dialogue must be a nonempty list')
        for turn in dialogue:
            if (not isinstance(turn, dict) or turn.get('role') not in ('usr', 'sys')
                    or not isinstance(turn.get('content'), str)):
                raise ValueError('Each turn needs role usr/sys and string content')
        counts[split] += 1
    if any(not counts[s] for s in ('train', 'calibration', 'dev')):
        raise ValueError('Every split must contain at least one case')
    if max_cases and max(counts.values()) > max_cases:
        raise ValueError('A split exceeds --max-cases-per-split; prepare a smaller input without splitting families or pairs')
    return cases, dict(counts)


def prefix(row):
    # Explicit whitelist: labels, family, pair_id and id never enter model input.
    turns = [{'role': t['role'], 'content': t['content']} for t in row['dialogue']]
    context = 'DIALOGUE_JSON\n' + json.dumps(turns, ensure_ascii=False, separators=(',', ':'))
    start_text = context + '\nCANDIDATE\n'
    return start_text + row['candidate'], len(start_text)


def peak_process_bytes():
    try:
        import psutil
        info = psutil.Process().memory_info()
        return getattr(info, 'peak_wset', getattr(info, 'peak_rss', None))
    except ImportError:
        if __import__('os').name == 'nt':
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                    (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                    'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                    'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
            data = Counters()
            data.cb = ctypes.sizeof(data)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(data), data.cb):
                return data.PeakWorkingSetSize
        else:
            import resource
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return value if __import__('sys').platform == 'darwin' else value * 1024
    return None


def main(args):
    started, cpu_started = time.perf_counter(), time.process_time()
    output = args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs) or output.exists():
        raise ValueError('Output must be a new directory inside runs')
    cases, counts = load_cases(args.data.resolve(), args.max_cases_per_split)
    checkpoint = DEFAULT_CHECKPOINT.resolve()
    layers = [p.resolve() for p in args.layers]
    # Capture local code as well as model data: imported research modules may change behavior.
    model_dir = Path(base.MODEL).resolve()
    model_files = [p for p in model_dir.rglob('*') if p.is_file()]
    weights = [p for p in model_files if p.suffix == '.safetensors']
    if not weights:
        raise ValueError('Base model safetensors missing')
    code_files = [*ROOT.joinpath('scripts').glob('*.py'), *ROOT.joinpath('spora').glob('*.py')]
    input_files = [args.data.resolve(), checkpoint, *(p / name for p in layers
                   for name in ('attention.pt', 'comparison.json')), *model_files, *code_files]
    source_hashes = {str(p.resolve()): digest(p) for p in dict.fromkeys(input_files)}
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    prepared = []
    for row in cases:
        text, candidate_start = prefix(row)
        if len(text) > args.max_chars:
            raise ValueError(f'Case {row["id"]} exceeds --max-chars; no truncation is performed')
        tokenized = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if len(tokenized['input_ids']) > 2048:
            raise ValueError(f'Case {row["id"]} exceeds the model 2048-token limit')
        covered = set()
        for begin, end in tokenized['offset_mapping']:
            covered.update(range(begin, end))
        if any(i not in covered for i in range(candidate_start, len(text))):
            raise ValueError(f'Candidate character alignment failed for {row["id"]}')
        prepared.append((text, candidate_start))
    vectors = []
    with local_model([checkpoint, *layers]) as model:
        model.eval().requires_grad_(False)
        extract = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer, depth=23, single_sequence=True)
        for text, start in prepared:
            with torch.inference_mode():
                value = extract([text])[0].detach().cpu().float()
                if value.ndim != 2 or len(value) != len(text):
                    raise ValueError('Feature alignment failed')
                vector = torch.cat((value.mean(0), value[start:].mean(0), value[-1]))
            vectors.append(vector.clone())
    del extract, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    x = torch.stack(vectors)
    split_indices = {split: [i for i, row in enumerate(cases) if row['split'] == split]
                     for split in ('train', 'calibration', 'dev')}
    targets = {axis: torch.tensor([labels.index(row[axis]) for row in cases]) for axis, labels in AXES.items()}
    head = EvidenceAxes(x.shape[1], args.hidden).cpu()
    tr = split_indices['train']
    losses = train(head, x[tr], {a: targets[a][tr] for a in AXES}, args.steps, args.batch_size,
                   args.seed, args.learning_rate)
    with torch.no_grad():
        probabilities = {axis: logits.softmax(-1) for axis, logits in head(x).items()}
    cal = split_indices['calibration']
    thresholds = {axis: choose_threshold(probabilities[axis][cal], targets[axis][cal]) for axis in AXES}
    majority = {axis: max(range(len(labels)), key=lambda i: int((targets[axis][tr] == i).sum()))
                for axis, labels in AXES.items()}
    metrics, details = {}, {}
    for split, indices in split_indices.items():
        rows = [cases[i] for i in indices]
        raw = {a: predictions(probabilities[a][indices], None) for a in AXES}
        adjusted = {a: predictions(probabilities[a][indices], thresholds[a]['threshold']) for a in AXES}
        baseline = {a: [majority[a]] * len(indices) for a in AXES}
        metrics[split] = {'majority': evaluate(rows, baseline), 'head_raw': evaluate(rows, raw),
                          'head_calibrated': evaluate(rows, adjusted)}
        details[split] = [{'id': row['id'], 'family': row['family'],
                           **({'pair_id': row['pair_id']} if 'pair_id' in row else {}),
                           **({'attitude_pair_id': row['attitude_pair_id']} if 'attitude_pair_id' in row else {}),
                           'gold': {a: row[a] for a in AXES},
                           'probabilities': {a: probabilities[a][i].tolist() for a in AXES},
                           'raw': {a: AXES[a][raw[a][j]] for a in AXES},
                           'calibrated': {a: AXES[a][adjusted[a][j]] if isinstance(adjusted[a][j], int)
                                          else adjusted[a][j] for a in AXES}}
                          for j, (i, row) in enumerate(zip(indices, rows, strict=True))]
    if any(digest(Path(path)) != value for path, value in source_hashes.items()):
        raise RuntimeError('An input or source file changed during the experiment')
    output.mkdir(parents=True, exist_ok=False)
    artifact = output / 'evidence_axes.pt'
    torch.save({'state_dict': head.state_dict(), 'input_width': x.shape[1], 'hidden': args.hidden,
                'axes': AXES, 'thresholds': thresholds}, artifact)
    prefixes = [{'id': row['id'], 'split': row['split'], 'prefix': text,
                 'candidate_start': start} for row, (text, start) in zip(cases, prepared, strict=True)]
    (output / 'prefixes.json').write_text(json.dumps(prefixes, ensure_ascii=False, indent=2), encoding='utf-8')
    report = {'scope': 'Conditional candidate classification; labels and synthetic provenance supplied by input; no autonomous extraction or real memory demonstrated.',
              'data_provenance': 'Input-provided; synthetic intervention design is not independently verified.',
              'source_sha256': source_hashes, 'weights_sha256': digest(artifact),
              'prefixes_sha256': digest(output / 'prefixes.json'),
              'settings': {'data': str(args.data.resolve()), 'checkpoint': str(checkpoint),
                           'layers': [str(p) for p in layers], 'seed': args.seed, 'steps': args.steps,
                           'batch_size': args.batch_size, 'learning_rate': args.learning_rate,
                           'hidden': args.hidden, 'max_chars': args.max_chars,
                           'max_cases_per_split': args.max_cases_per_split, 'threads': args.threads,
                           'feature_depth': 23, 'feature_pooling': ['all_characters_mean', 'candidate_mean', 'last_character'],
                           'torch_version': torch.__version__},
              'counts': counts, 'majority_train_labels': {a: AXES[a][majority[a]] for a in AXES},
              'thresholds': thresholds, 'training_loss_first': losses[0], 'training_loss_last': losses[-1],
              'metrics': metrics, 'cases': details,
              'resources': {'wall_seconds': time.perf_counter() - started,
                            'process_cpu_seconds': time.process_time() - cpu_started,
                            'peak_process_working_set_bytes': peak_process_bytes(),
                            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
                            'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None},
              'limitations': ['Supplied dialogue and candidate only; no candidate generation or factual verification.',
                              'Family and pair identifiers are checked, but semantic leakage or intervention validity is not verified.',
                              'Calibration optimizes a fixed abstention utility on a potentially small sample; no statistical guarantee.',
                              'The model can use formatting or synthetic cues; results do not establish performance on real data.',
                              'No personal memory integration; prefixes contain the original input text.']}
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'metrics': metrics, 'output': str(output)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', type=Path, nargs=2, metavar=('LAYER19', 'LAYER22'))
    parser.add_argument('--seed', type=int, default=17461)
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--hidden', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=.001)
    parser.add_argument('--max-chars', type=int, default=1000)
    parser.add_argument('--max-cases-per-split', type=int, default=0, help='0 disables limit; oversized input is rejected')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.hidden, args.max_chars, args.threads) < 1 or args.max_cases_per_split < 0 or not 0 < args.learning_rate < float('inf'):
        parser.error('Counts and learning rate must be positive; maximum cases must be nonnegative')
    main(args)

"""Train an isolated, gold-trigger-conditioned FewFC argument proposal head."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.spora_version_chat import FrozenTurnFeatures, base, local_model
from spora.language_training import atomic_save
from spora.research_trigger_roles import TriggerRoleHead, fit_trigger_roles, propose_trigger_roles


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/research/fewfc-20261127/rearranged/train_base.json'


def digest(path):
    value = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def load_rows(max_chars):
    rows, counts = [], Counter()
    with SOURCE.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            text = row['content']
            if not text or len(text) > max_chars or '\ufffd' in text:
                counts['excluded_text_length_or_replacement'] += 1
                continue
            events = []
            for event_number, event in enumerate(row['events']):
                triggers, arguments = [], []
                for item in event['mentions']:
                    start, end = item['span']
                    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(text) or text[start:end] != item['word']:
                        raise ValueError(f'Invalid original span on line {line_number}, event {event_number}')
                    (triggers if item['role'] == 'trigger' else arguments).append((item['role'], start, end))
                triggers = sorted(set(triggers))
                arguments = sorted(set(arguments))
                if len(triggers) != 1:
                    counts['excluded_event_trigger_count'] += 1
                    continue
                if any(a[0] == b[0] and a[1] < b[2] and b[1] < a[2]
                       for i, a in enumerate(arguments) for b in arguments[i + 1:]):
                    counts['excluded_event_same_role_overlap'] += 1
                    continue
                events.append({'event_number': event_number, 'type': event['type'],
                               'trigger': triggers[0][1:], 'arguments': arguments})
            # Same observable conditions with contradictory labels cannot be learned separately.
            grouped = {}
            for event in events:
                key = (event['type'], *event['trigger'])
                grouped.setdefault(key, []).append(event)
            retained = []
            for group in grouped.values():
                if any(event['arguments'] != group[0]['arguments'] for event in group[1:]):
                    counts['excluded_conflicting_condition_events'] += len(group)
                else:
                    retained.append(group[0])
                    counts['duplicate_condition_events'] += len(group) - 1
            if retained:
                rows.append({'id': row['id'], 'line': line_number, 'text': text, 'events': retained})
            else:
                counts['excluded_rows_without_eligible_events'] += 1
    return rows, counts


def check_offsets(tokenizer, text):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    offsets = encoded['offset_mapping']
    batch = tokenizer([text], padding=True, add_special_tokens=False, return_tensors='pt',
                      return_offsets_mapping=True)
    if batch['offset_mapping'][0].tolist() != [list(pair) for pair in offsets]:
        raise ValueError('Single and batched tokenizer offsets differ')
    if not offsets or len(offsets) > 2048:
        raise ValueError('Token count is empty or exceeds the backbone position limit')
    covered = [False] * len(text)
    for start, end in offsets:
        if not 0 <= start <= end <= len(text):
            raise ValueError('Tokenizer returned offsets outside original text')
        for i in range(start, end):
            covered[i] = True
    if not all(covered):
        raise ValueError('Tokenizer did not cover every original character')


def flatten(rows, features, roles, types, train):
    lookup = {role: index for index, role in enumerate(roles)}
    result = []
    for row in rows:
        for event in row['events']:
            labels = torch.zeros((len(row['text']), len(roles)), dtype=torch.long)
            for role, start, end in event['arguments']:
                if role in lookup:
                    labels[start, lookup[role]] = 1
                    labels[start + 1:end, lookup[role]] = 2
                elif train:
                    raise ValueError('Training role missing from vocabulary')
            result.append({'row': row, 'event': event, 'features': features[row['text']],
                           'trigger': event['trigger'], 'type_index': types.get(event['type'], 0),
                           'target': labels})
    return result


def main(args):
    output = args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if not output.is_relative_to(runs) or output == runs:
        raise ValueError('Output must be a new directory inside runs')
    model_dir = Path(base.MODEL)
    model_files = sorted(model_dir.glob('*.safetensors'))
    if not model_files:
        raise ValueError('Cannot record base model weight provenance')
    metadata_files = [model_dir / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json',
                      'special_tokens_map.json', 'model.safetensors.index.json') if (model_dir / name).is_file()]
    protected_paths = [SOURCE, args.checkpoint, Path(__file__), ROOT / 'spora/research_trigger_roles.py',
                       *model_files, *metadata_files, *(layer / name for layer in args.layers
                                                        for name in ('attention.pt', 'comparison.json'))]
    protected = {str(path.resolve()): digest(path) for path in protected_paths}
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rows, excluded = load_rows(args.max_chars)
    train = [r for r in rows if int(sha256(r['text'].encode('utf-8')).hexdigest()[:8], 16) % 5 != 0][:args.train_rows]
    dev = [r for r in rows if int(sha256(r['text'].encode('utf-8')).hexdigest()[:8], 16) % 5 == 0][:args.dev_rows]
    if len(train) != args.train_rows or len(dev) != args.dev_rows:
        raise ValueError('Insufficient eligible rows for the requested pilot')
    if {r['text'] for r in train} & {r['text'] for r in dev}:
        raise RuntimeError('Original text crossed partitions')
    roles = sorted({role for row in train for event in row['events'] for role, _, _ in event['arguments']})
    types = {kind: i + 1 for i, kind in enumerate(sorted({event['type'] for row in train for event in row['events']}))}
    if not roles:
        raise ValueError('No training argument roles')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    texts = list(dict.fromkeys(row['text'] for row in train + dev))
    for text in texts:
        check_offsets(tokenizer, text)
    features = {}
    with local_model([args.checkpoint, *args.layers]) as model:
        model.eval().requires_grad_(False)
        extract = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer, depth=23, single_sequence=True)
        for text in texts:
            tensor = extract([text])[0].detach().cpu().float()
            if tensor.ndim != 2 or tensor.shape[0] != len(text):
                raise ValueError('Feature length does not match original characters')
            features[text] = tensor
    del model, extract
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    training = flatten(train, features, roles, types, True)
    development = flatten(dev, features, roles, types, False)
    head = TriggerRoleHead(next(iter(features.values())).shape[-1], len(roles), len(types))
    if args.replay:
        saved = json.loads((args.replay / 'result.json').read_text(encoding='utf-8'))
        changed_code = {str(Path(__file__).resolve()), str((ROOT / 'spora/research_trigger_roles.py').resolve())}
        if any(saved['source_sha256'].get(path) != value for path, value in protected.items()
               if path not in changed_code):
            raise ValueError('Replay requires identical data, model and structure inputs')
        if saved['roles'] != roles or saved['event_types'] != types:
            raise ValueError('Replay role or event vocabulary differs')
        if saved['train_records'] != [{'line': r['line'], 'source_id': r['id']} for r in train] or saved['dev_records'] != [{'line': r['line'], 'source_id': r['id']} for r in dev]:
            raise ValueError('Replay data split differs')
        original_head = args.replay / 'trigger_roles.pt'
        if digest(original_head) != saved['head_sha256']:
            raise ValueError('Replay head digest differs')
        head.load_state_dict(torch.load(original_head, map_location='cpu', weights_only=True), strict=True)
        head.eval()
        losses = [saved['loss_first'], saved['loss_last']]
    else:
        losses = fit_trigger_roles(head, training, steps=args.steps, seed=args.seed, batch_size=args.batch_size,
                                   positive_weight=args.positive_weight)
    artifact = output / 'trigger_roles.pt'
    atomic_save(head.state_dict(), artifact)
    totals = Counter()
    details = []
    train_totals = Counter()
    for index, example in enumerate(training + development):
        row, event = example['row'], example['event']
        predictions = propose_trigger_roles(head, example['features'], row['text'], event['trigger'],
                                            example['type_index'], roles)
        gold = set(event['arguments'])
        predicted = {(p['role'], p['start'], p['end']) for p in predictions}
        if index < len(training):
            train_totals.update(gold=len(gold), predicted=len(predicted), correct=len(gold & predicted), events=1,
                                no_predictions=not predicted, exact=gold == predicted)
            continue
        totals.update(gold=len(gold), predicted=len(predicted), correct=len(gold & predicted), events=1,
                      no_gold_arguments=not gold, no_predictions=not predicted,
                      unseen_role_arguments=sum(role not in roles for role, _, _ in gold),
                      unseen_type_events=example['type_index'] == 0, exact=gold == predicted)
        details.append({'line': row['line'], 'source_id': row['id'], 'event_number': event['event_number'],
                        'event_type': event['type'], 'trigger': list(event['trigger']),
                        'trigger_text': row['text'][slice(*event['trigger'])],
                        'gold': [list(x) for x in sorted(gold)], 'predicted': predictions})
    metrics = dict(totals)
    metrics['precision'] = totals['correct'] / totals['predicted'] if totals['predicted'] else None
    metrics['recall'] = totals['correct'] / totals['gold'] if totals['gold'] else None
    if any(digest(Path(path)) != value for path, value in protected.items()):
        raise RuntimeError('An input changed during the experiment')
    report = {'source_sha256': protected, 'head_sha256': digest(artifact),
              'input_type': 'original FewFC financial text + gold trigger character span + gold event type',
              'metric': 'micro exact event type + trigger offsets + argument role + argument offsets',
              'roles': roles, 'event_types': types, 'train_rows': len(train), 'dev_rows': len(dev),
              'train_events': len(training), 'dev_events': len(development),
              'train_records': [{'line': r['line'], 'source_id': r['id']} for r in train],
              'dev_records': [{'line': r['line'], 'source_id': r['id']} for r in dev],
              'excluded': dict(excluded), 'settings': vars(args) | {'output': str(output),
                  'checkpoint': str(args.checkpoint), 'layers': [str(p) for p in args.layers],
                  'replay': str(args.replay) if args.replay else None},
              'loss_first': losses[0], 'loss_last': losses[-1], 'metrics': metrics,
              'train_metrics': dict(train_totals), 'replayed_head': str(args.replay) if args.replay else None,
              'events': details,
              'limitations': ['small training and development samples; no generalization claim',
                  'development split from training file; not an independent test',
                  'gold trigger and event type supplied; no trigger detection',
                  'unknown event types use an untrained embedding; unseen roles cannot be predicted',
                  'same-role overlaps and ambiguous conditions excluded',
                  'BIO scores are uncalibrated; no factuality or coreference assessment',
                  'financial text only; isolated candidates, no personal memory writes']}
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'metrics': metrics, 'train_events': len(training), 'dev_events': len(development)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', type=Path, nargs=2)
    parser.add_argument('--train-rows', type=int, default=32)
    parser.add_argument('--dev-rows', type=int, default=8)
    parser.add_argument('--max-chars', type=int, default=160)
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=17461)
    parser.add_argument('--positive-weight', type=float, default=4.0)
    parser.add_argument('--replay', type=Path)
    arguments = parser.parse_args()
    if min(arguments.train_rows, arguments.dev_rows, arguments.max_chars, arguments.steps, arguments.batch_size) < 1:
        parser.error('Counts, length, and steps must be positive')
    if arguments.positive_weight <= 0:
        parser.error('Positive class weight must be positive')
    main(arguments)

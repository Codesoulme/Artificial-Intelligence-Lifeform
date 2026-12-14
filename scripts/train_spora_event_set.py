"""Isolated FewFC event-set experiment; uses gold event types and triggers.

Reads only rearranged/train_base.json. All character offsets are half open.
Results are research artifacts and are never connected to personal memory.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.spora_version_chat import FrozenTurnFeatures, base, local_model
from scripts.train_spora_trigger_roles import check_offsets
from spora.research_event_set import EventSetHead, assignment, fit, measure, predict

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/research/fewfc-20261127/rearranged/train_base.json'


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def collect(max_chars, slots):
    """Coalesce exact text and conditions; keep every distinct annotated event."""
    texts = {}
    with SOURCE.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            text = row['content']
            record = texts.setdefault(text, {'text': text, 'records': [], 'groups': {}, 'bad_trigger': []})
            record['records'].append({'line': line_number, 'source_id': row['id']})
            for number, event in enumerate(row['events']):
                refs = {'line': line_number, 'source_id': row['id'], 'event_number': number}
                triggers, arguments = [], []
                for item in event['mentions']:
                    span = item['span']
                    if (len(span) != 2 or any(type(x) is not int for x in span)
                            or not 0 <= span[0] < span[1] <= len(text)
                            or text[span[0]:span[1]] != item['word']):
                        raise ValueError(f'Invalid source span at line {line_number}, event {number}')
                    (triggers if item['role'] == 'trigger' else arguments).append(
                        (item['role'], span[0], span[1]))
                if len(triggers) != 1:
                    record['bad_trigger'].append(refs)
                    continue
                key = (event['type'], triggers[0][1], triggers[0][2])
                group = record['groups'].setdefault(key, {'events': {}, 'annotation_count': 0})
                # Preserve duplicate mention information as an exclusion, not silent deduplication.
                canonical = tuple(sorted(arguments))
                group['events'].setdefault(canonical, []).append(refs)
                group['annotation_count'] += 1
    accepted, exclusions, counts = [], [], Counter()
    for text, record in texts.items():
        text_reasons = []
        if not text or len(text) > max_chars:
            text_reasons.append('empty_or_over_length')
        if '\ufffd' in text:
            text_reasons.append('replacement_character')
        if record['bad_trigger']:
            # An unlocatable condition may belong to any other group in this text.
            text_reasons.append('invalid_trigger_count')
        for (kind, start, end), group in record['groups'].items():
            events = list(group['events'])
            reasons = list(text_reasons)
            if len(events) > slots:
                reasons.append('slot_overflow')
            if any(len({role for role, _, _ in event}) != len(event) for event in events):
                reasons.append('multiple_spans_or_duplicate_mentions_per_role')
            # Repeated copies of the same text may contain inconsistent annotations.
            # Treating their union as several events invents an event multiplicity.
            # Exclude the whole condition until independently adjudicated.
            annotations_by_line = defaultdict(set)
            for event, refs in group['events'].items():
                for ref in refs:
                    annotations_by_line[ref['line']].add(event)
            if len(annotations_by_line) > 1 and len({frozenset(x) for x in annotations_by_line.values()}) > 1:
                reasons.append('disagreeing_duplicate_annotations')
            info = {'text_sha256': sha256(text.encode('utf-8')).hexdigest(),
                    'records': record['records'], 'type': kind, 'trigger': [start, end],
                    'distinct_events': len(events), 'annotated_events': group['annotation_count'],
                    'event_sources': [{'arguments': [list(x) for x in event], 'references': refs}
                                      for event, refs in group['events'].items()]}
            counts['source_groups'] += 1
            counts['source_distinct_events'] += len(events)
            counts['duplicate_event_annotations'] += group['annotation_count'] - len(events)
            if reasons:
                info['reasons'] = reasons
                exclusions.append(info)
                counts['excluded_groups'] += 1
                counts['excluded_distinct_events'] += len(events)
                for reason in reasons:
                    counts[reason + '_groups'] += 1
                    counts[reason + '_distinct_events'] += len(events)
            else:
                accepted.append({'text': text, 'type': kind, 'trigger': (start, end),
                                 'events': events, 'info': info})
        if record['bad_trigger']:
            counts['invalid_trigger_events'] += len(record['bad_trigger'])
            exclusions.append({'text_sha256': sha256(text.encode('utf-8')).hexdigest(),
                               'reasons': ['invalid_trigger_count_unassigned_events'],
                               'event_references': record['bad_trigger']})
        if not record['groups']:
            counts['texts_without_assignable_groups'] += 1
    counts['source_texts'] = len(texts)
    counts['eligible_groups'] = len(accepted)
    return accepted, exclusions, counts


def add_metrics(total, counts):
    total.update(counts)


def finish_metrics(counts):
    result = dict(counts)
    for label, numerator, denominator in (
        ('event_precision', 'exact_events', 'predicted_events'),
        ('event_recall', 'exact_events', 'gold_events'),
        ('argument_precision', 'matched_arguments', 'predicted_arguments'),
        ('argument_recall', 'matched_arguments', 'gold_arguments'),
        ('set_accuracy', 'exact_sets', 'groups'),
        ('event_count_accuracy', 'correct_event_count', 'groups')):
        result[label] = counts[numerator] / counts[denominator] if counts[denominator] else None
    return result


@torch.inference_mode()
def score_diagnostic(head, examples):
    """Summarize gold boundaries versus absence after the same event-level assignment."""
    totals = Counter()
    differences = []
    for example in examples:
        existence, boundary = head(example['features'], example['trigger'], example['type_index'])
        log_e = existence.log_softmax(-1)
        log_b = boundary.log_softmax(-1)
        absent_event = -log_e[:, 0]
        costs = []
        for event in example['target']:
            indices = event[None, :, :, None].expand(head.slots, -1, -1, -1)
            costs.append(-log_e[:, 1] - log_b.gather(-1, indices).squeeze(-1).mean((1, 2)))
        slots = assignment((torch.stack(costs) - absent_event[None, :]).detach())
        length = len(example['features'])
        for event, slot in zip(example['target'], slots, strict=True):
            for role, (start, end) in enumerate(event.tolist()):
                if start == length:
                    totals['absent_gold_roles'] += 1
                    continue
                totals['present_gold_roles'] += 1
                for side, index in enumerate((start, end)):
                    scores = boundary[slot, role, side]
                    rank = int((scores > scores[index]).sum()) + 1
                    totals['top1_boundaries'] += rank == 1
                    totals['top5_boundaries'] += rank <= 5
                    totals['gold_above_absence'] += bool(scores[index] > scores[length])
                    differences.append(float(scores[index] - scores[length]))
    totals['gold_minus_absent_mean'] = sum(differences) / len(differences) if differences else None
    return dict(totals)


def main(args):
    output = args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs):
        raise ValueError('Output must be a new directory inside runs')
    model_dir = Path(base.MODEL)
    model_weights = sorted(model_dir.glob('*.safetensors'))
    if not model_weights:
        raise ValueError('Base model weights missing')
    metadata = [model_dir / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json',
                'special_tokens_map.json', 'model.safetensors.index.json') if (model_dir / name).is_file()]
    paths = [SOURCE, args.checkpoint, Path(__file__), ROOT / 'spora/research_event_set.py',
             ROOT / 'scripts/train_spora_trigger_roles.py', ROOT / 'scripts/spora_version_chat.py',
             ROOT / 'scripts/audit_spora_dialogue_working_state.py', *model_weights, *metadata,
             *(layer / name for layer in args.layers for name in ('attention.pt', 'comparison.json'))]
    provenance = {str(path.resolve()): digest(path) for path in paths}
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    groups, exclusions, counts = collect(args.max_chars, args.slots)
    by_text = defaultdict(list)
    for group in groups:
        by_text[group['text']].append(group)
    train_texts = [text for text in by_text if int(sha256(text.encode('utf-8')).hexdigest()[:8], 16) % 5 != 0][:args.train_texts]
    dev_pool = [text for text in by_text if int(sha256(text.encode('utf-8')).hexdigest()[:8], 16) % 5 == 0]
    multi = [text for text in dev_pool if any(len(group['events']) > 1 for group in by_text[text])]
    if len(multi) < args.dev_multi:
        raise ValueError('Not enough distinct development texts with shared-trigger events')
    dev_texts = multi[:args.dev_multi]
    dev_texts += [text for text in dev_pool if text not in dev_texts][:args.dev_texts - len(dev_texts)]
    if len(train_texts) != args.train_texts or len(dev_texts) != args.dev_texts:
        raise ValueError('Not enough eligible distinct texts for the requested split')
    training = [g for text in train_texts for g in by_text[text]]
    development = [g for text in dev_texts for g in by_text[text]]
    roles = sorted({role for g in training for event in g['events'] for role, _, _ in event})
    types = {kind: i for i, kind in enumerate(sorted({g['type'] for g in training}))}
    if not roles or not types:
        raise ValueError('Training split has no role or type vocabulary')
    eligible_dev = []
    for g in development:
        reasons = []
        if g['type'] not in types:
            reasons.append('unseen_type')
        if any(role not in roles for event in g['events'] for role, _, _ in event):
            reasons.append('unseen_role')
        if reasons:
            exclusions.append(g['info'] | {'reasons': reasons, 'partition': 'development'})
            counts['dev_vocabulary_excluded_groups'] += 1
            counts['dev_vocabulary_excluded_events'] += len(g['events'])
            for reason in reasons:
                counts[reason + '_dev_groups'] += 1
                counts[reason + '_dev_events'] += len(g['events'])
        else:
            eligible_dev.append(g)
    if not eligible_dev:
        raise ValueError('No representable development groups remain')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    selected_texts = list(dict.fromkeys(g['text'] for g in training + eligible_dev))
    for text in selected_texts:
        check_offsets(tokenizer, text)
    features = {}
    with local_model([args.checkpoint, *args.layers]) as model:
        model.eval().requires_grad_(False)
        extract = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer, depth=23, single_sequence=True)
        for text in selected_texts:
            with torch.inference_mode():
                value = extract([text])[0].detach().cpu().float().clone()
            if value.ndim != 2 or len(value) != len(text):
                raise ValueError('Character feature alignment failed')
            # Clone outside inference mode so head autograd can save inputs.
            features[text] = value.clone()
    del model, extract
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    lookup = {role: index for index, role in enumerate(roles)}
    def make_example(g):
        length = len(g['text'])
        target = torch.full((len(g['events']), len(roles), 2), length, dtype=torch.long)
        for i, event in enumerate(g['events']):
            for role, start, end in event:
                target[i, lookup[role]] = torch.tensor([start, end - 1])
        return {'features': features[g['text']], 'trigger': g['trigger'],
                'type_index': types[g['type']], 'target': target}
    train_examples = [make_example(g) for g in training]
    dev_examples = [make_example(g) for g in eligible_dev]
    head = EventSetHead(next(iter(features.values())).shape[-1], len(roles), len(types), args.slots)
    if args.replay:
        saved = json.loads((args.replay / 'result.json').read_text(encoding='utf-8'))
        old = saved['source_sha256']
        mutable_scripts = {str(Path(__file__).resolve()), str((ROOT / 'spora/research_event_set.py').resolve())}
        if any(old.get(path) != value for path, value in provenance.items() if path not in mutable_scripts):
            raise ValueError('Replay requires identical data, model, structure and feature extraction')
        if roles != saved['roles'] or types != saved['event_types']:
            raise ValueError('Replay vocabulary differs')
        if ([sha256(t.encode('utf-8')).hexdigest() for t in train_texts] != saved['selection']['train_text_sha256'] or
            [sha256(t.encode('utf-8')).hexdigest() for t in dev_texts] != saved['selection']['dev_text_sha256']):
            raise ValueError('Replay text split differs')
        source_head = args.replay / 'event_set.pt'
        if digest(source_head) != saved['head_sha256']:
            raise ValueError('Replay head digest differs')
        head.load_state_dict(torch.load(source_head, map_location='cpu', weights_only=True), strict=True)
        head.eval()
        losses = [saved['loss_first'], saved['loss_last']]
    else:
        losses = fit(head, train_examples, args.steps, args.batch_size, args.seed, args.learning_rate,
                     present_weight=args.present_weight)
    metrics, details = {}, {}
    for name, data, examples in [('train', training, train_examples), ('development', eligible_dev, dev_examples)]:
        total, entries = Counter(), []
        multi_total = Counter()
        for group, example in zip(data, examples):
            predicted = predict(head, example, roles, args.threshold)
            measured = measure(group['events'], predicted)
            add_metrics(total, measured)
            if len(group['events']) > 1:
                add_metrics(multi_total, measured)
            entries.append(group['info'] | {'predicted_events': [[list(a) for a in event] for event in predicted]})
        metrics[name], details[name] = finish_metrics(total), entries
        metrics[name]['multiple_event_groups'] = finish_metrics(multi_total)
    if any(digest(Path(path)) != value for path, value in provenance.items()):
        raise RuntimeError('An input changed during the experiment')
    output.mkdir(parents=True, exist_ok=False)
    artifact = output / 'event_set.pt'
    torch.save(head.state_dict(), artifact)
    report = {'source_sha256': provenance, 'head_sha256': digest(artifact),
              'settings': {'checkpoint': str(args.checkpoint), 'layers': [str(p) for p in args.layers],
                           'output': str(output), 'train_texts': args.train_texts, 'dev_texts': args.dev_texts,
                           'max_chars': args.max_chars, 'slots': args.slots, 'steps': args.steps,
                           'batch_size': args.batch_size, 'seed': args.seed,
                           'learning_rate': args.learning_rate, 'threshold': args.threshold,
                           'present_weight': args.present_weight, 'dev_multi': args.dev_multi},
              'roles': roles, 'event_types': types, 'source_counts': dict(counts),
              'selection': {'train_text_sha256': [sha256(t.encode('utf-8')).hexdigest() for t in train_texts],
                            'dev_text_sha256': [sha256(t.encode('utf-8')).hexdigest() for t in dev_texts],
                            'train_groups': len(training), 'dev_groups_before_vocabulary_filter': len(development),
                            'dev_groups_scored': len(eligible_dev),
                            'dev_multi_groups_scored': sum(len(g['events']) > 1 for g in eligible_dev)},
              'excluded': exclusions, 'loss_first': losses[0], 'loss_last': losses[-1],
              'score_diagnostics': {'train': score_diagnostic(head, train_examples),
                                    'development': score_diagnostic(head, dev_examples)},
              'metrics': metrics, 'groups': details,
              'limitations': ['Gold event type and trigger; no trigger detection or end-to-end evaluation',
                              'Development is a text-grouped subset of train_base, not official test',
                              'Whole conditions excluded on overflow or multiple spans per role',
                              'Duplicate identical event annotations merged with references preserved',
                              'Metrics apply only to scored representable groups; excluded counts are separate',
                              'Existence threshold is uncalibrated; no factuality or coreference validation',
                              'Financial text only; no personal memory integration']}
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'metrics': metrics, 'source_counts': dict(counts)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', type=Path, nargs=2)
    parser.add_argument('--train-texts', type=int, default=32)
    parser.add_argument('--dev-texts', type=int, default=8)
    parser.add_argument('--max-chars', type=int, default=160)
    parser.add_argument('--slots', type=int, default=4)
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=17461)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--present-weight', type=float, default=1.0)
    parser.add_argument('--dev-multi', type=int, default=0,
                        help='Minimum selected development texts with a shared-trigger group')
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args()
    if min(args.train_texts, args.dev_texts, args.max_chars, args.slots, args.steps, args.batch_size) < 1 or args.slots > 8:
        parser.error('Counts must be positive; slots must be at most eight')
    if args.learning_rate <= 0 or args.present_weight <= 0 or not 0 < args.threshold < 1:
        parser.error('Learning rate must be positive and threshold between zero and one')
    if not 0 <= args.dev_multi <= args.dev_texts:
        parser.error('The number of multiple-event development texts must fit the development set')
    main(args)

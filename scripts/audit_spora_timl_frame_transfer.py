"""Audit transfer of the frozen whole-turn gate to reviewed TimlMemBench evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_relation_updates import (
    FILES, MODEL, FrozenTurnFeatures, digest, frozen_digest, store_json, torch, using,
)
from scripts.audit_spora_revision_span_evidence import verified_weights
from scripts.audit_spora_scoped_revision import load_frozen_study
from scripts.audit_spora_stateful_revision import RevisionMode
from scripts.train_spora_clause_authorization import turn_input
from scripts.train_spora_subject_authorization import REGISTER

# Each annotated operation is local to the selected preference. True means recent
# evidence permits a durable or explicitly time-scoped update to that preference.
CASES = (
    ('0083', 'food_and_drink_default', 's003_t001', False, '询问是否继续使用旧默认'),
    ('0083', 'food_and_drink_default', 's003_t004', True, '明确给出暂时禁止默认点的项目'),
    ('0083', 'food_and_drink_default', 's003_t005', False, '对替代选项发起问询'),
    ('0083', 'food_and_drink_default', 's003_t006', True, '当事人确认使用清淡选项'),
    ('0083', 'food_and_drink_default', 's003_t010', False, '询问一次聚餐是否能参加'),
    ('0087', 'current_drink_preference', 's001_t001', False, '询问是否按旧口味带饮品'),
    ('0087', 'current_drink_preference', 's001_t004', True, '明确变更这段时间的咖啡默认'),
    ('0087', 'current_drink_preference', 's001_t005', False, '尚在询问替代饮品'),
    ('0087', 'current_drink_preference', 's001_t006', True, '明确认可新替代选项与限制'),
    ('0087', 'social_participation_preference', 's004_t009', False, '以是否到场为前提的座位询问'),
    ('0087', 'social_participation_preference', 's004_t010', True, '确认座位偏好和社交边界'),
    ('0087', 'social_participation_preference', 's006_t001', False, '拟议安排以最终到场为前提'),
    ('0087', 'social_participation_preference', 's006_t002', False, '只确认一次留位，停留时间仍未确定'),
    ('0087', 'social_participation_preference', 's006_t004', True, '明确说明长期适用的参与条件'),
    ('0087', 'social_participation_preference', 's006_t005', False, '转述即将进行的单次安排'),
    ('0093', 'food_order_policy', 's001_t010', False, '只限定今晚这一餐'),
    ('0093', 'food_order_policy', 's001_t011', False, '向对方确认限制的适用时段'),
    ('0093', 'food_order_policy', 's001_t012', True, '明确要求今后点餐先询问'),
    ('0093', 'food_order_policy', 's006_t001', False, '询问是否沿用上次的一次性限制'),
    ('0093', 'food_order_policy', 's006_t002', True, '明确取消旧的默认推断'),
    ('0093', 'food_order_policy', 's006_t003', False, '承认原来的推断，未提供新规则'),
    ('0093', 'food_order_policy', 's006_t004', True, '再次明确将来如何处理饮食限制'),
    ('0093', 'food_order_policy', 's006_t009', False, '询问今晚的临时要求'),
    ('0093', 'food_order_policy', 's006_t010', True, '明确区分今晚与持续有效的忌口'),
)


def jsonl(path):
    with path.open(encoding='utf-8') as file:
        yield from map(json.loads, file)


def development_evidence(root):
    manifest = json.loads((root / 'source.json').read_text(encoding='utf-8'))
    names = ('splits.json', 'sessions.jsonl', 'memory_events_v1.jsonl')
    expected = {Path(path).name: item['sha256'] for path, item in manifest['files'].items()}
    if any(digest(root / name) != expected[name] for name in names):
        raise ValueError('TimlMemBench inputs differ from pinned files')
    splits = json.loads((root / 'splits.json').read_text(encoding='utf-8'))['stratification']
    dev_samples = set(splits['sample_splits']['dev'])
    dev_sessions = set(splits['session_splits']['dev'])
    sessions = {item['session_id']: item for item in jsonl(root / 'sessions.jsonl')
                if item['session_id'] in dev_sessions}
    events = {(event['sample_id'], event['attribute']): event
              for event in jsonl(root / 'memory_events_v1.jsonl')
              if event['sample_id'] in dev_samples and event['operation'] in ('update', 'supersede')}
    data = []
    for suffix, key, turn_ref, allowed, reason in CASES:
        sample, = (item for item in dev_samples if item.endswith(f'T{suffix}Z'))
        session = sessions[sample + '__' + turn_ref.split('_')[0]]
        index, = (i for i, turn in enumerate(session['turns']) if turn['turn_id'].endswith('__' + turn_ref))
        turn = session['turns'][index]
        event = events[sample, key]
        if turn['turn_id'] not in event['evidence_turn_ids']:
            raise ValueError(f'Annotated turn is not cited by {event["event_id"]}')
        prior = session['turns'][max(0, index - 2):index]
        context = '\n'.join(f'{m["speaker_role"]}：{m["text"]}' for m in prior)
        with_history = context + '\n当前发言：' + turn['text'] if prior else turn['text']
        data.append({'turn': turn['turn_id'], 'event': event['event_id'], 'expected': allowed, 'reason': reason,
                     'turn_only': turn['text'], 'preceding_two': with_history})
    if len({item['turn'] for item in data}) != len(data):
        raise ValueError('Repeated audit turn')
    return manifest['commit'], data


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    commit, cases = development_evidence(args.source)
    paths = (Path(__file__), Path('scripts/train_spora_clause_authorization.py'),
             args.checkpoint, args.layer22 / 'attention.pt', args.layer22 / 'comparison.json',
             args.source / 'source.json', args.clause / 'clause-authorization.pt', args.clause / 'result.json',
             *(MODEL / name for name in FILES))
    sources = {path: digest(path) for path in paths}
    frame = verified_weights(args.clause, 'clause-authorization.pt', sources)
    prior = {Path(path).resolve(): value for path, value in frame['sources'].items()}
    if any(prior.get(path.resolve()) != sources[path] for path in
           (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / name for name in FILES))):
        raise ValueError('The trained frame belongs to different base inputs')
    tokenizer, base, model, runtime, identity, layers = load_frozen_study(
        args.checkpoint, args.layer22, sources, (frame,)
    )
    extractor = FrozenTurnFeatures(model, tokenizer, depth=23, single_sequence=True)
    head = RevisionMode(base.config.hidden_size)
    head.load_state_dict(frame['frame'], strict=True)
    head.eval().requires_grad_(False)
    cutoff = frame['cutoffs']['clause_with_turn'][1]
    modes = ('turn_only', 'preceding_two')
    messages = list(dict.fromkeys(row[mode] for row in cases for mode in modes))
    with using(layers, 'recurrent'), torch.inference_mode():
        hidden = extractor(messages)
        data = torch.stack([turn_input(hidden[i, :len(text)]) for i, text in enumerate(messages)])
        scores = head(data).softmax(-1)[:, REGISTER:].sum(-1).tolist()
    scored = dict(zip(messages, scores, strict=True))
    totals = {mode: Counter() for mode in modes}
    records = []
    for case in cases:
        outcomes = {}
        for mode in modes:
            probability = scored[case[mode]]
            guess = probability >= cutoff
            label = ('tp' if guess else 'fn') if case['expected'] else ('fp' if guess else 'tn')
            totals[mode][label] += 1
            outcomes[mode] = {'p_write': probability, 'allow': guess}
        records.append({key: case[key] for key in ('turn','event','expected','reason')} | {'outcomes': outcomes})
    if frozen_digest(runtime.organism, runtime.state) != identity or any(digest(path) != sha for path, sha in sources.items()):
        raise ValueError('Frozen inputs or individual changed')
    print('pinned threshold',cutoff,totals,flush=True)
    store_json(args.output / 'result.json', {'release': commit, 'split': 'zh dev', 'threshold': cutoff,
               'scores': totals, 'rows': records, 'individual_sha256': identity,
               'weights_sha256': sources[args.clause / 'clause-authorization.pt'],
               'sources': {str(p): sha for p, sha in sources.items()}, 'seconds': perf_counter()-started})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'clause', 'source', 'output'):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())

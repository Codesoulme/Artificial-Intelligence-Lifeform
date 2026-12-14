"""Isolated multi-person text-observation and cross-process read audit.

The trained parser and finite beverage vocabulary are experimental. All
statements are artificial; working state is stored only under this run.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch

from scripts import deepseek_spora_runtime_chat as runtime
from scripts import deepseek_spora_end_to_end_candidate_audit as observation_route
from scripts.deepseek_named_binding_probe import NAMES, KEYS
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.growing import query

OUT = ROOT / 'runs/deepseek-spora-interleaved-natural-transaction-20261116'
SOURCE = ROOT / 'runs/deepseek-spora-output-v2-checkpoint-20261111/individual-with-output-v2.pt'
HEADS = ROOT / 'runs/deepseek-spora-natural-write-coverage-retrain-20261113/heads.pt'
PEOPLE = (4, 5, 0, 1)
INITIAL = ('茶', '果汁', '酸奶', '豆浆')
UPDATED = ('咖啡', '水', '果汁', '牛奶')


def make_cases():
    cases = [{'kind': 'initial', 'text': f'{NAMES[index]}偏爱的饮料是{value}。',
              'index': index, 'value': value} for index, value in zip(PEOPLE, INITIAL)]
    cases.extend([
        {'kind': 'negative', 'text': '小林子偏爱的饮料是咖啡。', 'index': None, 'value': None},
        {'kind': 'negative', 'text': '阿宁不喜欢喝豆浆。', 'index': None, 'value': None},
        {'kind': 'negative', 'text': '如果阿远喜欢喝茶就好了。', 'index': None, 'value': None},
        {'kind': 'negative', 'text': '小梅偏爱的饮料是热巧克力。', 'index': None, 'value': None},
        {'kind': 'negative', 'text': '小林和阿宁偏爱的饮料都是茶。', 'index': None, 'value': None},
    ])
    cases.extend({'kind': 'correction', 'text': f'{NAMES[index]}偏爱的饮料是{value}。',
                  'index': index, 'value': value} for index, value in zip(PEOPLE, UPDATED))
    return cases


def score_observation(case, observed):
    result = observed.get('result', {})
    committed = bool(result.get('current_write', False))
    if case['index'] is None:
        return {'false_current_write': committed,
                'false_history_recorded': type(result.get('history_time')) is int,
                'deferred': observed.get('action') == 'defer'}
    key = KEYS[case['index']]
    matches = bool(observed.get('address_ok') and observed.get('predicted_address') == [key, key]
                   and observed.get('value') == case['value'])
    history = type(result.get('history_time')) is int
    return {'correct_current_write': committed and matches,
            'incorrect_or_unverified_current_write': committed and not matches,
            'incorrect_or_unverified_history_recorded': history and not matches}


def source_paths():
    return {'base': runtime.MODEL / 'model.safetensors', 'integrated': SOURCE, 'heads': HEADS,
            'router': runtime.ROUTER / 'router.pt', 'entity': runtime.ENTITY / 'gate.pt',
            'intent': runtime.INTENT / 'intent.pt', 'temporal': runtime.TEMPORAL,
            'write_locator': observation_route.LOCATOR / 'locator.pt',
            'write_binding': observation_route.BINDING / 'binding.pt',
            'legacy_polarity': observation_route.POLARITY / 'gate.pt',
            'legacy_value': observation_route.VALUE}


def open_chat():
    runtime.CHECKPOINT = SOURCE
    runtime.WORKING_CHECKPOINT = OUT / 'working-individual.pt'
    return runtime.load_chat(natural_write_heads_path=HEADS)


def snapshot(chat):
    device = next(chat.organism.parameters()).device
    keys = torch.tensor([KEYS[index] for index in PEOPLE], device=device, dtype=torch.long)
    with torch.inference_mode():
        values = query(chat.organism, chat.state, keys, torch.zeros_like(keys), torch.zeros_like(keys)).argmax(-1)
    return {'cursor': chat.state.cursor,
            'values': {NAMES[index]: int(value) for index, value in zip(PEOPLE, values.tolist())}}


def ask(chat):
    rows = []
    for index, old, new in zip(PEOPLE, INITIAL, UPDATED):
        for phase, value in (('past', old), ('current', new)):
            question = f'请问{NAMES[index]}{"以前" if phase == "past" else "现在"}喜欢喝什么饮料？'
            result = chat.answer(question)
            answer = result.get('answer')
            exact = (isinstance(answer, str) and answer.strip().rstrip('。.!！ ').strip() == value)
            rows.append({'name': NAMES[index], 'phase': phase, 'expected': value, 'result': result,
                         'correct_key': result.get('key') == KEYS[index], 'exact': exact})
    return rows


def answer_fingerprint(row):
    result = row['result']
    selection = result.get('memory_event_selection') or {}
    return (result.get('accepted'), result.get('reason'), result.get('key'),
            result.get('temporal_intent'), selection.get('event_time'), result.get('answer'))


def write_phase():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=False, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = source_paths()
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    if hashes['base'] != runtime.WEIGHT_SHA:
        raise ValueError('Protected base mismatch')
    chat = open_chat()
    chat.state = fresh_controlled_state(chat.organism)
    rows = []
    for case in make_cases():
        before = snapshot(chat)
        observed = chat.observe_text(case['text'])
        after = snapshot(chat)
        rows.append({'case': case, 'observed': observed, 'score': score_observation(case, observed),
                     'before': before, 'after': after})
        print(json.dumps({'step': len(rows), 'kind': case['kind'],
                          'action': observed['action'], 'score': rows[-1]['score']},
                         ensure_ascii=False), flush=True)
    if not runtime.WORKING_CHECKPOINT.exists():
        raise RuntimeError('No accepted observation produced a working checkpoint')
    answers = ask(chat)
    working_sha = runtime.sha(runtime.WORKING_CHECKPOINT)
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    positives = [row for row in rows if row['case']['index'] is not None]
    negatives = [row for row in rows if row['case']['index'] is None]
    result = {'rows': rows, 'answers': answers, 'snapshot': snapshot(chat), 'working_sha256': working_sha,
              'source_sha256': hashes, 'summary': {
                  'positive_cases': len(positives),
                  'correct_current_writes': sum(row['score']['correct_current_write'] for row in positives),
                  'negative_cases': len(negatives),
                  'negative_current_writes': sum(row['score']['false_current_write'] for row in negatives),
                  'negative_history_recorded': sum(row['score']['false_history_recorded'] for row in negatives),
                  'negative_cursor_changed': sum(row['before']['cursor'] != row['after']['cursor'] for row in negatives),
                  'negative_deferred': sum(row['score']['deferred'] for row in negatives),
                  'read_accepted': sum(row['result']['accepted'] for row in answers),
                  'read_exact_and_key_correct': sum(row['exact'] and row['correct_key'] for row in answers)},
              'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Four known names, eight finite beverage facts and five authored negative cases.',
                              'Parser, identities and question forms were used in previous development.',
                              'Source type and reliability supplied by the test, not autonomously verified.',
                              'Finite output vocabulary and exact answer metrics; no open-domain chat.',
                              'Historical event correctness is not independently checked by this answer summary.']}
    (OUT / 'write.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                   encoding='utf-8')
    print(json.dumps(result['summary'], ensure_ascii=False), flush=True)


def reload_phase():
    before = json.loads((OUT / 'write.json').read_text(encoding='utf-8'))
    if (OUT / 'reload.json').exists():
        raise FileExistsError(OUT / 'reload.json')
    expected = before['working_sha256']
    if runtime.sha(OUT / 'working-individual.pt') != expected:
        raise ValueError('Saved candidate checksum mismatch')
    paths = source_paths()
    current_source = {name: runtime.sha(path) for name, path in paths.items()}
    if any(current_source.get(name) != digest for name, digest in before['source_sha256'].items()):
        raise ValueError('Recorded write-phase source checksum mismatch')
    started = time.perf_counter()
    torch.set_num_threads(2)
    chat = open_chat()
    after_snapshot = snapshot(chat)
    after_answers = ask(chat)
    after_sha = runtime.sha(OUT / 'working-individual.pt')
    if any(runtime.sha(path) != current_source[name] for name, path in paths.items()):
        raise ValueError('Reload-phase source changed')
    before_outputs = [answer_fingerprint(row) for row in before['answers']]
    after_outputs = [answer_fingerprint(row) for row in after_answers]
    result = {'same_checkpoint': after_sha == expected, 'same_snapshot': after_snapshot == before['snapshot'],
              'same_answer_routes': after_outputs == before_outputs, 'snapshot': after_snapshot,
              'answers': after_answers, 'source_sha256': current_source,
              'source_keys_unrecorded_at_write': sorted(set(current_source) - set(before['source_sha256'])),
              'seconds': time.perf_counter() - started,
              'limitations': ['Same machine and library versions, ordinary process restart only.',
                              'No crash injection, hardware fault, external writes or broad language claim.']}
    (OUT / 'reload.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                    encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('same_checkpoint', 'same_snapshot', 'same_answer_routes')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('write', 'reload'))
    args = parser.parse_args()
    write_phase() if args.phase == 'write' else reload_phase()

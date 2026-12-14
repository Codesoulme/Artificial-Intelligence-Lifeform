"""Independently reload one isolated consensus trajectory and inspect its events."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_named_binding_probe import KEYS, NAMES
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, snapshot, source_paths
from spora.growing import query
from spora.internal_memory import read_provenance

RUN = ROOT / 'runs/deepseek-spora-consensus-fresh-transaction-20261117'
OUT = RUN / 'reload-audit.json'


def build_expectations(rows):
    events, current = [], {}
    for row in rows:
        case, observed = row['case'], row['observed']
        result = observed['result']
        if type(result.get('history_time')) is not int:
            continue
        if case['index'] is None or observed.get('value') != case['value']:
            raise ValueError('Unexpected or unverified event')
        key = KEYS[case['index']]
        if observed.get('predicted_address') != [key, key] or not observed.get('address_ok'):
            raise ValueError('Unexpected event address')
        events.append({'key': key, 'name': NAMES[case['index']], 'time': result['history_time'],
                       'value': case['value'], 'action': result['action'], 'source': result['source']})
        if result.get('current_write'):
            current[case['index']] = case['value']
    if len({row['time'] for row in events}) != len(events):
        raise ValueError('Duplicate event time')
    return events, current


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    files = {**source_paths(), 'result': RUN / 'result.json', 'working': RUN / 'working-individual.pt'}
    hashes = {name: runtime.sha(path) for name, path in files.items()}
    before = json.loads(files['result'].read_text(encoding='utf-8'))
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['working'] != before['working_sha256']
            or any(before['source_sha256'][key] != hashes[key] for key in source_paths())):
        raise ValueError('Source or saved individual mismatch')
    events, current = build_expectations(before['rows'])
    if len(events) != 4 or len(current) != 3:
        raise ValueError('Unexpected trajectory')
    torch.set_num_threads(2)
    runtime.CHECKPOINT = SOURCE
    runtime.WORKING_CHECKPOINT = files['working']
    chat = runtime.load_chat(natural_write_heads_path=HEADS)
    restored = snapshot(chat)
    device = next(chat.organism.parameters()).device
    details = []
    for event in events:
        key, mode, when = [torch.tensor([v], dtype=torch.long, device=device)
                           for v in (event['key'], 1, event['time'])]
        with torch.inference_mode():
            value = int(query(chat.organism, chat.state, key, mode, when).argmax(-1)[0])
            provenance = read_provenance(chat.organism, chat.state, event['key'], event['time'])
        details.append({**event, 'observed_value_index': value,
                        'value_matches': value == WORDS.index(event['value']),
                        'provenance': provenance,
                        'source_action_match': provenance.get('source') == event['source']
                        and provenance.get('action') == event['action']})
    current_checks = {NAMES[index]: {'expected': value, 'observed_index': restored['values'][NAMES[index]],
                                     'matches': restored['values'][NAMES[index]] == WORDS.index(value)}
                      for index, value in current.items()}
    if any(runtime.sha(path) != hashes[name] for name, path in files.items()):
        raise ValueError('Read-only input changed')
    result = {'same_snapshot': restored == before['rows'][-1]['after'], 'snapshot': restored,
              'current': current_checks, 'events': details, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started,
              'limitations': ['Oracle keys and event times are taken from the transaction record.',
                              'Reject cases checked via prior cursor and file hashes, not all tensors at every event.',
                              'One same-machine process restart, not crash recovery or hardware-failure test.',
                              'No natural-language question routing, generated answer, unknown identity, or long-term capacity test.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'same_snapshot': result['same_snapshot'], 'current': current_checks,
                      'events': details}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

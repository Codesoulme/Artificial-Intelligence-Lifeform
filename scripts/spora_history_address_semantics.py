"""Check whether a growing SPORA state distinguishes old and current values."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from scripts.open_base_baseline import INDIVIDUAL, INDIVIDUAL_SHA, sha
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.growing import capacity, grow, query
from spora.internal_memory import observe_sourced
from spora.language_training import frozen_digest

OUTPUT = ROOT / 'runs/spora-history-address-semantics-20261110.json'


@torch.no_grad()
def run():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if sha(INDIVIDUAL) != INDIVIDUAL_SHA:
        raise ValueError('Protected individual mismatch')
    torch.manual_seed(4821)
    torch.set_num_threads(2)
    model, original, _ = __import__('spora.growing', fromlist=['load']).load(INDIVIDUAL, 'cpu')
    original_digest = frozen_digest(model, original)
    state = fresh_controlled_state(model)
    if capacity(model, state) < 2:
        state = grow(model, state)
    key, old_value, new_value = 8, 1, 6
    state, first = observe_sourced(model, state, key, old_value, 'direct', 1.0)
    state, correction = observe_sourced(model, state, key, new_value, 'direct', 1.0)
    device = next(model.parameters()).device
    queries = {
        'current': (0, 0),
        'event_zero': (1, 0),
        'event_one': (1, 1),
    }
    results = {}
    for name, (mode, time) in queries.items():
        keys = torch.tensor([key], device=device)
        modes = torch.tensor([mode], device=device)
        times = torch.tensor([time], device=device)
        logits = query(model, state, keys, modes, times)
        results[name] = {'prediction': int(logits.argmax(-1)), 'expected': old_value if name == 'event_zero' else new_value,
                         'finite': bool(torch.isfinite(logits).all())}
    if (sha(INDIVIDUAL) != INDIVIDUAL_SHA or frozen_digest(model, original) != original_digest):
        raise ValueError('Protected individual changed')
    report = {'status': 'controlled_temporal_semantics_development_only',
              'individual_sha256': INDIVIDUAL_SHA, 'key': key, 'old_value': old_value, 'new_value': new_value,
              'writes': [first, correction], 'cursor': state.cursor, 'results': results,
              'page_count': len(state.pages), 'limitations': [
                  'Two synthetic direct observations at one finite address in one new state.',
                  'Checks native SPORA time-address semantics only; no language model or natural query involved.',
                  'Does not establish source truth, correction robustness, persistence or open-world behavior.']}
    with OUTPUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'results': results, 'cursor': state.cursor}), flush=True)


if __name__ == '__main__':
    run()

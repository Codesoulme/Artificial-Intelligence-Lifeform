"""Replay all revision-state suites with online tensor shadow validation."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, digest, frozen_digest, load_full_streamed, load_integrated_runtime, store_json, torch,
)
from spora.research_learned_revision_state import LearnedRevisionState


def safe_name(value):
    return re.sub(r'[^A-Za-z0-9_.-]', '_', value)


def load_suites(paths):
    suites = []
    for path in paths:
        document = json.loads(path.read_text(encoding='utf-8'))
        for scenario in document['scenarios']:
            suites.append(dict(scenario, name=f'{path.stem}/{scenario["name"]}', source=path))
    if len({scenario['name'] for scenario in suites}) != len(suites):
        raise ValueError('Duplicate scenario names across suites')
    return suites


def main(args):
    started = perf_counter()
    scenarios = load_suites(args.data)
    sources = {path: digest(path) for path in (
        args.checkpoint, args.head, args.result, *args.data,
        *(MODEL / name for name in ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json')),
        Path(__file__),
    )}
    args.output.mkdir(parents=True, exist_ok=False)
    state_root = args.output / 'states'
    state_root.mkdir()
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    model = runtime.decoder.base
    identity = frozen_digest(runtime.organism, runtime.state)
    results = []
    checks = 0
    passed = 0
    for scenario in scenarios:
        state_path = state_root / f'{safe_name(scenario["name"])}.json'
        revision = LearnedRevisionState.from_files(
            args.head, args.result, model, tokenizer, state_path=state_path,
            tensor_primary=args.tensor_primary,
        )
        rows = []
        for turn in scenario['turns']:
            revision.observe(turn['question'])
            answer = revision.answer(turn['question'])
            required = turn.get('required', ())
            forbidden = turn.get('forbidden', ())
            checked = bool(required or forbidden)
            success = bool(
                checked and answer is not None
                and all(re.search(pattern, answer) for pattern in required)
                and all(not re.search(pattern, answer) for pattern in forbidden)
            )
            checks += checked
            passed += success
            rows.append({'question': turn['question'], 'answer': answer,
                         'required': required, 'forbidden': forbidden,
                         'checked': checked, 'passed': success})
        association = state_path.with_name(state_path.stem + '-associations.pt')
        provenance = state_path.with_name(state_path.stem + '-provenance.pt')
        if association.exists() and revision.projection is None:
            raise ValueError(f'Tensor shadow disappeared for {scenario["name"]}')
        if provenance.exists() and revision.provenance_projection is None:
            raise ValueError(f'Provenance tensor disappeared for {scenario["name"]}')
        results.append({
            'name': scenario['name'],
            'turns': rows,
            'roles': revision.state.roles,
            'holders': revision.state.holders,
            'role_focus': revision.state.role_focus,
            'holder_focus': revision.state.holder_focus,
            'association_bytes': association.stat().st_size if association.exists() else 0,
            'provenance_bytes': provenance.stat().st_size if provenance.exists() else 0,
            'events': len(revision.state.events),
        })
        print(scenario['name'], sum(row['passed'] for row in rows), checks, flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != value for path, value in sources.items()):
        raise ValueError('The individual or an input changed')
    store_json(args.output / 'result.json', {
        'scenarios': results,
        'summary': {'scenarios': len(scenarios), 'checks': checks, 'passed': passed},
        'tensor_primary': args.tensor_primary,
        'individual_sha256': identity,
        'sources': {str(path): value for path, value in sources.items()},
        'seconds': perf_counter() - started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })
    print({'scenarios': len(scenarios), 'checks': checks, 'passed': passed}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('head', type=Path)
    parser.add_argument('result', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('data', nargs='+', type=Path)
    parser.add_argument('--tensor-primary', action='store_true')
    main(parser.parse_args())

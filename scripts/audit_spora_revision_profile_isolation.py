"""Audit simultaneous learned revision profiles against tensor cross-talk."""

import argparse
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, digest, frozen_digest, load_full_streamed,
    load_integrated_runtime, store_json, torch,
)
from spora.research_learned_revision_state import LearnedRevisionState


PROFILE_TURNS = (
    ('a', '顾宁负责核对名单。'),
    ('b', '顾安负责核对名单。'),
    ('b', '宋禾把指南针借给许宁。'),
    ('a', '叶岚把雨伞借给顾安。'),
    ('a', '顾宁换成布置会场。'),
    ('b', '顾安换成检查设备。'),
    ('a', '撤回刚才的更新。'),
)

CHECKS = (
    ('a', '顾宁现在负责什么？', '顾宁核对名单。'),
    ('b', '顾安现在负责什么？', '顾安检查设备。'),
    ('a', '雨伞现在谁拿着？', '顾安。'),
    ('b', '指南针现在谁拿着？', '许宁。'),
    ('a', '雨伞谁借出的？', '叶岚。'),
    ('b', '指南针谁借出的？', '宋禾。'),
)


def main(args):
    started = perf_counter()
    sources = {path: digest(path) for path in (
        args.checkpoint, args.head, args.result,
        *(MODEL / name for name in ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json')),
        Path(__file__),
    )}
    args.output.mkdir(parents=True, exist_ok=False)
    profile_root = args.output / 'profiles'
    profile_root.mkdir()
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    model = runtime.decoder.base
    identity = frozen_digest(runtime.organism, runtime.state)
    profiles = {
        name: LearnedRevisionState.from_files(
            args.head, args.result, model, tokenizer,
            state_path=profile_root / f'{name}.json', tensor_primary=True,
        )
        for name in ('a', 'b')
    }
    trace = []
    for name, text in PROFILE_TURNS:
        profiles[name].observe(text)
        trace.append({'profile': name, 'text': text})
    for profile in profiles.values():
        profile.answer('现在谁负责什么？')

    rows = []
    for name, question, expected in CHECKS:
        actual = profiles[name].answer(question)
        rows.append({
            'profile': name,
            'question': question,
            'expected': expected,
            'actual': actual,
            'passed': actual == expected,
        })

    restored = {
        name: LearnedRevisionState.from_files(
            args.head, args.result, model, tokenizer,
            state_path=profile_root / f'{name}.json', tensor_primary=True,
        )
        for name in ('a', 'b')
    }
    restore_rows = []
    for name, question, expected in CHECKS:
        actual = restored[name].answer(question)
        restore_rows.append({
            'profile': name,
            'question': question,
            'expected': expected,
            'actual': actual,
            'passed': actual == expected,
        })

    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != value for path, value in sources.items()):
        raise ValueError('The individual or an input changed')
    report = {
        'trace': trace,
        'live': rows,
        'restored': restore_rows,
        'summary': {
            'live_passed': sum(row['passed'] for row in rows),
            'live_checks': len(rows),
            'restored_passed': sum(row['passed'] for row in restore_rows),
            'restored_checks': len(restore_rows),
        },
        'individual_sha256': identity,
        'sources': {str(path): value for path, value in sources.items()},
        'seconds': perf_counter() - started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    }
    store_json(args.output / 'result.json', report)
    print(report['summary'], flush=True)
    if not all(row['passed'] for row in rows + restore_rows):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('head', type=Path)
    parser.add_argument('result', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())

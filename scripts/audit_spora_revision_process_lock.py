"""Audit same-profile concurrent writes from independent processes."""

import argparse
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

from spora.research_file_lock import exclusive_file_lock
from spora.research_revision_persistence import load_revision_state, save_revision_state
from spora.research_revision_state import RevisionState


CASES = (
    '顾宁负责核对名单。',
    '顾安负责记录时间。',
    '宋禾负责布置会场。',
    '宋川负责调试音响。',
    '叶岚负责分发材料。',
    '叶青负责检查设备。',
    '江遥负责拍摄照片。',
    '江岸负责收录名单。',
    '林舟负责打开入口。',
    '林川负责关闭入口。',
    '沈砚负责安排座位。',
    '沈安负责维护秩序。',
)


def worker(state_path, text):
    lock_path = state_path.with_name(state_path.name + '.lock')
    with exclusive_file_lock(lock_path):
        state, revision = load_revision_state(state_path, 'a' * 64)
        before = state.snapshot()
        state.observe(text)
        if state.snapshot() != before:
            save_revision_state(state_path, state, 'a' * 64, revision)


def main(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    state_path = args.output / 'state.json'
    save_revision_state(state_path, RevisionState(), 'a' * 64, 0)
    context = multiprocessing.get_context('spawn')
    processes = [
        context.Process(target=worker, args=(state_path, case))
        for case in CASES
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
        if process.is_alive():
            process.terminate()
            process.join()
            raise TimeoutError('A revision writer process did not finish')
        if process.exitcode != 0:
            raise RuntimeError(f'Revision writer exited with {process.exitcode}')

    restored, revision = load_revision_state(state_path, 'a' * 64)
    expected = {case[4:8] for case in CASES}
    checks = {
        'revision_number': revision,
        'role_count': len(restored.roles),
        'event_count': len(restored.events),
        'unique_updates': len({event['update'] for event in restored.events}),
        'all_tasks_present': set(restored.roles) == expected,
        'lock_file_exists': state_path.with_name(state_path.name + '.lock').exists(),
    }
    report = {
        'checks': checks,
        'roles': restored.roles,
        'workers': len(processes),
        'seconds': perf_counter() - started,
    }
    (args.output / 'result.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print({key: value for key, value in checks.items() if key != 'revision_number'}, flush=True)
    if (checks['revision_number'] != len(CASES) + 1
            or checks['role_count'] != len(CASES)
            or checks['event_count'] != len(CASES)
            or checks['unique_updates'] != len(CASES)
            or not checks['all_tasks_present']
            or not checks['lock_file_exists']):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())

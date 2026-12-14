"""Compare single- and double-recurrent layouts through the Windows launcher."""

import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
from time import perf_counter

from scripts.audit_spora_fresh_dialogue import digest
from scripts.train_spora_recurrent_counterfactual import store_json


ROOT = Path(__file__).resolve().parents[1]
WRITES = (
    ('/记 裴舟 | 见面地点 | 松台 | 2026-01-14', 'saved', 1, (), ()),
    ('/记 裴舟 | 用品 | 纸伞 | 2026-01-14', 'saved', 2, (), ()),
    ('/记 裴洲 | 见面地点 | 西亭 | 2026-01-14', 'saved', 3, (), ()),
    ('/记 裴舟 | 见面地点 | 南桥 | 2026-01-15', 'saved', 4, (), ()),
    ('/记 裴舟 | 用品 | 竹篮 | 2026-01-15', 'saved', 5, (), ()),
)
READS = (
    ('请查裴舟的见面地点当前版；查裴舟的用品当前版。', 'read', (4, 5), ('南桥', '竹篮'), ('松台', '纸伞', '西亭')),
    ('请查裴舟的见面地点上一版；查裴舟的用品当前版。', 'read', (1, 5), ('松台', '竹篮'), ('南桥', '纸伞', '西亭')),
    ('请查裴舟的用品首版；查裴舟的见面地点当前版。', 'read', (2, 4), ('纸伞', '南桥'), ('松台', '竹篮', '西亭')),
    ('请查裴洲的见面地点当前版。', 'read', (3,), ('西亭',), ('南桥', '松台')),
    ('请查裴舟的见面地点截至2026-01-14的记录。', 'read', (1,), ('松台',), ('南桥', '西亭')),
    ('/成句 裴舟 | 见面地点当前版 | 用品上一版 | 周六上午 | 给裴舟写一句提醒，说明几点在哪见，要带什么。',
     'composed', (4, 2), ('南桥', '纸伞', '周六上午'), ('松台', '竹篮', '西亭')),
)
DIALOGUES = (
    ('图书归还', ('写一句提醒，周二下班把画册还到春芽楼。', '改到周四，楼还是那一栋。',
              '画册也换成字典。给我最终那句提醒。'),
     ('周四', '字典', '春芽楼'), ('周二', '画册')),
    ('取件留言', ('帮我给小陆留话，去碧河站拿纸箱，拿完送到一号门。', '把一号门改成七号门。',
              '其他安排照旧。重新写一句完整留言给小陆。'),
     ('碧河站', '纸箱', '七号门'), ('一号门',)),
    ('两处场所', ('写一句话，排练在明石馆，演出在竹纹厅。', '演出改到雨声厅，排练维持原样。',
              '告诉同伴排练和演出都在哪。'),
     ('明石馆', '雨声厅'), ('竹纹厅',)),
    ('等待批准', ('设备需要管理员确认才能借。麻烦给同伴写一条说明。', '管理员说还在核对，没有批准。',
              '今天能先把设备借走吗？用一句话回答。'),
     (('不能', '不可以', '不要', '暂不', '等批准', '等确认', '还未批准'),), ()),
)


def replay(profile, flags, prompts, composition):
    started = perf_counter()
    process = subprocess.run(
        ['cmd.exe', '/d', '/c', 'spora_version_chat.cmd', '--json', '--profile', str(profile),
         '--composition', str(composition), '--reply-tokens', '96', *map(str, flags)],
        cwd=ROOT, input='\n'.join([*prompts, '/退出', '']), capture_output=True, encoding='utf-8', timeout=320,
    )
    if process.returncode:
        raise RuntimeError(process.stderr or process.stdout)
    responses = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    if len(responses) != len(prompts):
        raise ValueError(f'Expected {len(prompts)} replies, got {len(responses)}')
    return responses, perf_counter() - started


def matches(answer, required, forbidden):
    return (all(value in answer if isinstance(value, str) else any(item in answer for item in value)
                for value in required) and not any(value in answer for value in forbidden))


def check_memory(cases, replies):
    checks = []
    for (question, kind, id_or_selection, required, forbidden), reply in zip(cases, replies, strict=True):
        selection = reply.get('record') if kind == 'saved' else tuple(reply.get('selected', ()))
        valid = (reply['kind'] == kind and selection == id_or_selection
                 and matches(reply['answer'], required, forbidden))
        checks.append({'question': question, 'expected': kind, 'selection': id_or_selection,
                       'reply': reply, 'passed': valid})
    return checks


def compare_layout(output, flags, composition):
    output.mkdir()
    profile = (output / 'profile').resolve()
    first_cases = (*WRITES, *READS)
    first, first_seconds = replay(profile, flags, [question for question, *_ in first_cases], composition)
    archive = profile / 'versions.sqlite3'
    first_digest = digest(archive)
    restart_cases = (('上一版', 'clarify', (), (), ()), *READS)
    prompts = [question for question, *_ in restart_cases]
    for _, turns, _, _ in DIALOGUES:
        prompts.extend(('/清空对话', *turns))
    restart, restart_seconds = replay(profile, flags, prompts, composition)
    first_checks = check_memory(first_cases, first)
    restart_checks = check_memory(restart_cases, restart[:len(restart_cases)])
    dialogue = []
    responses = iter(restart[len(restart_cases):])
    for name, turns, required, forbidden in DIALOGUES:
        reset = next(responses)
        replies = [next(responses) for _ in turns]
        ordinary = reset['kind'] == 'reset' and all(r['kind'] == 'chat' and not r['selected'] for r in replies)
        dialogue.append({'name': name, 'questions': turns, 'replies': replies, 'ordinary': ordinary,
                         'passed': ordinary and matches(replies[-1]['answer'], required, forbidden)})
    with sqlite3.connect(archive.as_uri() + '?mode=ro', uri=True) as connection:
        integrity = connection.execute('PRAGMA integrity_check').fetchone()[0]
        count = connection.execute('SELECT COUNT(*) FROM versions').fetchone()[0]
    report = {'first': first_checks, 'restart': restart_checks, 'dialogues': dialogue,
              'archive_readonly': first_digest == digest(archive), 'integrity': integrity,
              'records': count, 'first_seconds': first_seconds, 'restart_seconds': restart_seconds}
    store_json(output / 'result.json', report)
    print(output.name, 'memory', sum(r['passed'] for r in first_checks), '/', len(first_checks),
          'restart', sum(r['passed'] for r in restart_checks), '/', len(restart_checks),
          'dialogues', sum(r['passed'] for r in dialogue), '/', len(dialogue), flush=True)
    for row in [*first_checks, *restart_checks]:
        if not row['passed']:
            print(row, flush=True)
    return report


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = (Path(__file__), ROOT / 'scripts/spora_version_chat.py', ROOT / 'spora_version_chat.cmd',
              args.checkpoint, *(folder / 'attention.pt' for folder in (args.layer19, args.layer22)))
    sources = {path: digest(path) for path in inputs}
    layouts = {'layer22': ('--recurrent-layer22', args.checkpoint, args.layer22),
               'dual': ('--recurrent', args.checkpoint, args.layer19, args.layer22)}
    reports = {name: compare_layout(args.output / name, flags, args.composition) for name, flags in layouts.items()}
    if any(digest(path) != value for path, value in sources.items()):
        raise ValueError('An input changed during the comparison')
    store_json(args.output / 'result.json', {'layouts': reports, 'sources': {str(k): v for k, v in sources.items()}})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ('output', 'checkpoint', 'layer19', 'layer22'):
        cli.add_argument(argument, type=Path)
    cli.add_argument('--composition', type=Path, default=Path('runs/spora-typed-composition-v1'))
    main(cli.parse_args())

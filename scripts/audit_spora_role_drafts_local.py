"""Replay location drafts and long-term version reads through the Windows launcher."""

import argparse
import sqlite3
from pathlib import Path

from scripts.audit_spora_fresh_dialogue import digest
from scripts.audit_spora_layer22_local import replay
from scripts.train_spora_recurrent_counterfactual import store_json


PAIR = '装订 | 交稿'
OPEN = '/草拟地点 ' + PAIR
READ = '/报地点 ' + PAIR
SAVE = '/记 岑溪 | 饮品 | 红茶'
PERSISTENT = '请查岑溪的饮品当前版。'


def answer(location_a, location_b):
    return {'contains': (f'装订在{location_a}', f'交稿在{location_b}'), 'copies': 2, 'ended': True}


def run(profile, flags, cases):
    replies, elapsed = replay(profile, flags, [line for line, _, _ in cases], Path('runs/spora-typed-composition-v1'))
    scored = []
    for (line, kind, expected), reply in zip(cases, replies, strict=True):
        fields = {key: value for key, value in expected.items() if key != 'contains'}
        passed = (reply['kind'] == kind and all(reply.get(k) == val for k, val in fields.items())
                  and all(term in reply['answer'] for term in expected.get('contains', ())))
        scored.append({'line': line, 'expected': kind, 'reply': reply, 'passed': passed})
        if not passed:
            print(scored[-1], flush=True)
    return {'seconds': elapsed, 'checks': scored, 'passed': sum(row['passed'] for row in scored)}


FIRST = (
    (SAVE, 'saved', {'record': 1}),
    (OPEN, 'draft_opened', {'missing': ['装订', '交稿']}),
    ('/补地点 装订 | 柳台', 'draft_staged', {'missing': ['交稿']}),
    ('/确认地点', 'draft_held', {'missing': ['交稿']}),
    (READ, 'draft_unconfirmed', {'missing': ['装订', '交稿']}),
    ('/补地点 交稿 | 石桥', 'draft_staged', {'missing': []}),
    (READ, 'draft_unconfirmed', {'missing': ['装订', '交稿']}),
    ('/确认地点', 'draft_confirmed', {'roles': ['装订', '交稿']}),
    (READ, 'draft_read', answer('柳台', '石桥')),
    (OPEN, 'draft_opened', {}),
    ('/补地点 装订 | 谷楼', 'draft_staged', {}),
    (PERSISTENT, 'read', {'selected': [1], 'contains': ('红茶',)}),
    ('/补地点 校对 | 南台', 'error', {}),
    (READ, 'draft_read', answer('柳台', '石桥')),
    ('/补地点 交稿 | 雨亭', 'draft_staged', {'missing': []}),
    ('/撤回地点', 'draft_retracted', {}),
    ('/确认地点', 'error', {}),
    (READ, 'draft_read', answer('柳台', '石桥')),
    (OPEN, 'draft_opened', {}),
    ('/补地点 装订 | 谷楼', 'draft_staged', {}),
    ('/确认地点 装订', 'draft_confirmed', {'roles': ['装订']}),
    (READ, 'draft_read', answer('谷楼', '石桥')),
    ('/确认地点', 'draft_held', {'missing': ['交稿']}),
    ('/补地点 交稿 | 雨亭', 'draft_staged', {'missing': []}),
    ('/补地点 交稿 | 灯馆', 'draft_staged', {'missing': []}),
    (READ, 'draft_read', answer('谷楼', '石桥')),
    ('/确认地点', 'draft_confirmed', {'roles': ['交稿']}),
    (READ, 'draft_read', answer('谷楼', '灯馆')),
    (OPEN, 'draft_opened', {}),
    ('/补地点 交稿 | 雨亭', 'draft_staged', {'missing': ['装订']}),
)

RESTART = (
    ('/确认地点', 'error', {}),
    (READ, 'draft_unconfirmed', {'missing': ['装订', '交稿']}),
    (PERSISTENT, 'read', {'selected': [1], 'contains': ('红茶',)}),
    (OPEN, 'draft_opened', {}),
    ('/清空对话', 'reset', {}),
    ('/地点草案', 'error', {}),
    (PERSISTENT, 'read', {'selected': [1], 'contains': ('红茶',)}),
)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    profile = (args.output / 'profile').resolve()
    flags = ('--recurrent-layer22', args.checkpoint, args.layer22, '--role-drafts', args.reader)
    first = run(profile, flags, FIRST)
    print('first', first['passed'], len(FIRST), flush=True)
    database = profile / 'versions.sqlite3'
    previous = digest(database)
    restart = run(profile, flags, RESTART)
    print('restart', restart['passed'], len(RESTART), flush=True)
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as connection:
        integrity = connection.execute('PRAGMA integrity_check').fetchone()[0]
        versions = connection.execute('SELECT COUNT(*) FROM versions').fetchone()[0]
    unchanged = previous == digest(database)
    store_json(args.output / 'result.json', {'first': first, 'restart': restart, 'unchanged': unchanged,
               'integrity': integrity, 'versions': versions})
    if (first['passed'], restart['passed'], integrity, versions, unchanged) != (len(FIRST), len(RESTART), 'ok', 1, True):
        raise SystemExit(1)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'reader', 'output'):
        cli.add_argument(name, type=Path)
    main(cli.parse_args())

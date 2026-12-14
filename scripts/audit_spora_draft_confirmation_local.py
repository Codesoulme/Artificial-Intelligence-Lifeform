"""Check revision-bound draft confirmation and persistent recall using the local launcher."""

import argparse
from pathlib import Path
import sqlite3

from scripts.audit_spora_fresh_dialogue import digest
from scripts.audit_spora_role_drafts_local import OPEN, PERSISTENT, READ, SAVE, answer, run
from scripts.train_spora_recurrent_counterfactual import store_json


FIRST = (
    (SAVE, 'saved', {'record': 1}),
    ('确认提交。', 'draft_review_none', {}),
    (OPEN, 'draft_opened', {}),
    ('把装订的地点改到柳台。', 'draft_staged', {}),
    ('/确认地点', 'draft_held', {'missing': ['交稿']}),
    ('确认提交。', 'draft_review_none', {}),
    ('交稿地点补成石桥。', 'draft_staged', {}),
    ('确认这份地点草案。', 'draft_review', {'operation': 'confirm', 'values': {'装订': '柳台', '交稿': '石桥'}}),
    ('确认撤回。', 'draft_review_mismatch', {'operation': 'confirm'}),
    ('请翻译「确认提交」。', 'chat', {}),
    ('现在能不能确认提交这份草案？', 'draft_status', {}),
    (READ, 'draft_unconfirmed', {'missing': ['装订', '交稿']}),
    ('确认提交。', 'draft_confirmed', {'roles': ['装订', '交稿']}),
    ('确认提交。', 'draft_review_none', {}),
    (READ, 'draft_read', answer('柳台', '石桥')),
    (OPEN, 'draft_opened', {}),
    ('装订地点补成谷楼，交稿场地改到雨亭。', 'draft_staged', {}),
    ('/确认地点 装订', 'draft_review', {'operation': 'confirm', 'roles': ['装订'], 'values': {'装订': '谷楼'}}),
    ('取消这次地点操作。', 'draft_review_cancelled', {}),
    ('确认提交。', 'draft_review_none', {}),
    (READ, 'draft_read', answer('柳台', '石桥')),
    ('/确认地点 装订', 'draft_review', {'operation': 'confirm', 'values': {'装订': '谷楼'}}),
    ('装订地点补成云楼。', 'draft_staged', {}),
    ('确认提交。', 'draft_review_expired', {}),
    (READ, 'draft_read', answer('柳台', '石桥')),
    ('/确认地点 装订', 'draft_review', {'operation': 'confirm', 'values': {'装订': '云楼'}}),
    ('确认提交。', 'draft_confirmed', {'roles': ['装订']}),
    (READ, 'draft_read', answer('云楼', '石桥')),
    ('/撤回地点', 'draft_review', {'operation': 'retract', 'roles': ['交稿'], 'values': {'交稿': '雨亭'}}),
    ('确认提交。', 'draft_review_mismatch', {'operation': 'retract'}),
    (PERSISTENT, 'read', {'selected': [1], 'contains': ('红茶',)}),
    ('确认撤回。', 'draft_retracted', {}),
    (READ, 'draft_read', answer('云楼', '石桥')),
    (OPEN, 'draft_opened', {}),
    ('交稿地点补成灯馆。', 'draft_staged', {}),
    ('撤回这份地点草案。', 'draft_review', {'operation': 'retract', 'values': {'交稿': '灯馆'}}),
    ('/清空对话', 'reset', {}),
    ('确认撤回。', 'draft_review_none', {}),
    (OPEN, 'draft_opened', {}),
    ('/撤回地点', 'draft_review', {'operation': 'retract', 'values': {}}),
)

RESTART = (
    ('确认撤回。', 'draft_review_none', {}),
    ('/地点草案', 'error', {}),
    (READ, 'draft_unconfirmed', {'missing': ['装订', '交稿']}),
    (PERSISTENT, 'read', {'selected': [1], 'contains': ('红茶',)}),
)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    profile = (args.output / 'profile').resolve()
    flags = ('--recurrent-layer22', args.checkpoint, args.layer22, '--role-drafts', args.reader,
             '--natural-role-drafts', '--draft-confirmation')
    first = run(profile, flags, FIRST)
    print('first', first['passed'], len(FIRST), flush=True)
    db = profile / 'versions.sqlite3'
    snapshot = digest(db)
    restart = run(profile, flags, RESTART)
    print('restart', restart['passed'], len(RESTART), flush=True)
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as connection:
        integrity = connection.execute('PRAGMA integrity_check').fetchone()[0]
        record_count = connection.execute('SELECT COUNT(*) FROM versions').fetchone()[0]
    unchanged = digest(db) == snapshot
    result = {'first': first, 'restart': restart, 'integrity': integrity, 'record_count': record_count, 'unchanged': unchanged}
    store_json(args.output / 'result.json', result)
    if (first['passed'], restart['passed'], integrity, record_count, unchanged) != (len(FIRST), len(RESTART), 'ok', 1, True):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('checkpoint', 'layer22', 'reader', 'output'):
        parser.add_argument(field, type=Path)
    main(parser.parse_args())

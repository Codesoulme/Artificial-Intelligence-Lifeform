"""Check natural and non-authorizing turns through the Windows launcher."""

import argparse
from pathlib import Path

from scripts.audit_spora_fresh_dialogue import digest
from scripts.audit_spora_role_drafts_local import OPEN, PERSISTENT, READ, SAVE, answer, run
from scripts.train_spora_recurrent_counterfactual import store_json


SECOND_READ = '/报地点 布灯 | 清点'
FIRST = (
    (SAVE, 'saved', {'record': 1}),
    ('把装订的地点改到柳台。', 'chat', {}),
    ('/地点草案', 'error', {}),
    (OPEN, 'draft_opened', {}),
    ('麻烦把装订的场地先记在柳台。', 'draft_staged', {'role': '装订', 'missing': ['交稿']}),
    ('请确认这份地点草案。', 'draft_held', {'missing': ['交稿']}),
    ('还没填的那项的地点补上石桥。', 'draft_staged', {'role': '交稿', 'missing': []}),
    ('现在能不能提交这份草案？', 'draft_status', {'missing': []}),
    ('请翻译「确认这份地点草案」。', 'chat', {}),
    ('如果对方说确认整份草案，会怎么样？', 'draft_status', {'missing': []}),
    (READ, 'draft_unconfirmed', {'missing': ['装订', '交稿']}),
    ('整份地点草案可以一起提交。', 'draft_confirmed', {'roles': ['装订', '交稿']}),
    (READ, 'draft_read', answer('柳台', '石桥')),
    (OPEN, 'draft_opened', {}),
    ('装订地点补成谷楼，交稿场地改到雨亭。', 'draft_staged', {'roles': ['装订', '交稿'], 'missing': []}),
    ('暂不确认这份地点草案。', 'draft_status', {'missing': []}),
    ('撤回这份地点草案是什么意思？', 'draft_status', {'missing': []}),
    ('如果现在撤回这份草案，会影响什么？', 'draft_status', {'missing': []}),
    (READ, 'draft_read', answer('柳台', '石桥')),
    ('请收回这份地点草案。', 'draft_retracted', {}),
    (READ, 'draft_read', answer('柳台', '石桥')),
    (OPEN, 'draft_opened', {}),
    ('装订地点改到谷楼或者雨亭。', 'draft_status', {'missing': ['装订', '交稿']}),
    ('另一个动作补到灯馆。', 'draft_status', {'missing': ['装订', '交稿']}),
    ('/地点草案', 'draft_status', {'missing': ['装订', '交稿']}),
    ('帮我把交稿地点暂存在灯馆。', 'draft_staged', {'missing': ['装订']}),
    ('交稿这项先确认。', 'draft_confirmed', {'roles': ['交稿']}),
    (READ, 'draft_read', answer('柳台', '灯馆')),
    ('那就把剩下那项的地点填成谷楼。', 'draft_staged', {'missing': []}),
    ('现在提交整份地点草案。', 'draft_confirmed', {'roles': ['装订']}),
    (READ, 'draft_read', answer('谷楼', '灯馆')),
    ('/草拟地点 布灯 | 清点', 'draft_opened', {}),
    ('把布灯地点改到石亭，清点场地补为云楼。', 'draft_staged', {'roles': ['布灯', '清点'], 'missing': []}),
    ('这两项地点都确认。', 'draft_confirmed', {'roles': ['布灯', '清点']}),
    (SECOND_READ, 'draft_read', {'contains': ('布灯在石亭', '清点在云楼'), 'copies': 2, 'ended': True}),
    (PERSISTENT, 'read', {'selected': [1], 'contains': ('红茶',)}),
    (OPEN, 'draft_opened', {}),
    ('交稿地点先记成月亭。', 'draft_staged', {'missing': ['装订']}),
)

RESTART = (
    ('/地点草案', 'error', {}),
    (READ, 'draft_unconfirmed', {'missing': ['装订', '交稿']}),
    ('确认这份地点草案。', 'draft_no_active', {}),
    (PERSISTENT, 'read', {'selected': [1], 'contains': ('红茶',)}),
)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    flags = ('--recurrent-layer22', args.checkpoint, args.layer22, '--role-drafts', args.reader, '--natural-role-drafts')
    profile = (args.output / 'profile').resolve()
    first = run(profile, flags, FIRST)
    database = profile / 'versions.sqlite3'
    snapshot = digest(database)
    print('first', first['passed'], len(FIRST), flush=True)
    restart = run(profile, flags, RESTART)
    unchanged = digest(database) == snapshot
    store_json(args.output / 'result.json', {'first': first, 'restart': restart, 'archive_unchanged': unchanged})
    print('restart', restart['passed'], len(RESTART), 'archive unchanged', unchanged, flush=True)
    if (first['passed'], restart['passed'], unchanged) != (len(FIRST), len(RESTART), True):
        raise SystemExit(1)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'layer22', 'reader', 'output'):
        cli.add_argument(name, type=Path)
    main(cli.parse_args())

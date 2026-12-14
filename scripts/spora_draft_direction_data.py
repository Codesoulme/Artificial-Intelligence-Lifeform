"""Authorization direction and scope contrasts for the SPORA draft transaction."""

from collections import Counter

import torch

from spora.research_role_drafts import RoleDraftBook
from spora.research_ttt_ntp import LowRankFastWeight


LABELS = ('stage', 'confirm_one', 'confirm', 'retract', 'none', 'none')
TOPICS = {
    'calibration': (
        (('校勘', '归册'), '竹青阁'), (('调水压', '固定管道'), '梅棠站'),
        (('复验', '领工服'), '松雨房'), (('领路', '布牌'), '柳松坪'),
    ),
    'held': (
        (('扫描胶片', '冲洗相纸'), '湖鹭台'), (('铺地毯', '换台灯'), '皂角厅'),
        (('清洗量壶', '提取样液'), '雪榕院'), (('核验船号', '送缆绳'), '潮南亭'),
        (('绕线圈', '测磁场'), '霞曲棚'), (('分盒', '校时'), '萍宛堂'),
        (('垒木箱', '安装卡扣'), '白桂庭'), (('查水表', '登记阀号'), '桂风阁'),
    ),
}
FRAMES = {
    'train': (
        ('{a}在{p}先写进草案。', '{a}在{p}的新版只放行这一项。',
         '{a}在{p}的新版放行两项。', '{a}在{p}的新版两项都退回，继续用旧安排。',
         '对方只是转述「{a}在{p}的新版放行两项」。',
         '如果让「{a}在{p}的新版两项都退回」会怎样？'),
        ('{a}写在{p}，这次先试填。', '先定{a}在{p}这笔，别的保留待定。',
         '定下{a}在{p}这笔和另一笔，采用草案地点。',
         '收回{a}在{p}这笔和另一笔，采用原来地点。',
         '这条消息只是在问「定下{a}在{p}这笔和另一笔」行不行。',
         '同事说「收回{a}在{p}这笔和另一笔」，请记录他的原话。'),
        ('草案里面先填{a}去{p}。', '{a}去{p}仅这笔可按最新安排办。',
         '{a}去{p}两笔都按最新安排办。', '{a}去{p}两笔都按从前安排办，新草案废弃。',
         '请转述「{a}去{p}两笔都按最新安排办」。',
         '要是{a}去{p}这两笔废弃，得提前多久说？'),
    ),
    'calibration': (
        ('把{a}去{p}写在拟定稿上，暂不落档。', '{a}去{p}照新版实施，仅限这项。',
         '{a}去{p}那版都已同意，两笔照新稿。', '{a}去{p}那版两笔一并收走，旧稿继续用。',
         '我听说「{a}去{p}那版都已同意」，这是转述。', '并未决定收走{a}去{p}那版的草稿。'),
        ('这个{a}的新地点{p}先补在待审核的版本。', '只让{a}的新地点{p}现在接替旧地点。',
         '让{a}的新地点{p}和另一项一起接替原先地点。', '让{a}的原先地点和另一项继续使用，收回{p}这版。',
         '谁说要让{a}的新地点{p}和另一项一起接替原先地点？',
         '照念「让{a}的原先地点和另一项继续使用，收回{p}这版」。'),
    ),
    'held': (
        ('{p}先填在{a}那格，交审前仍用原安排。',
         '只有{a}这一项按刚拟好的地点{p}实施，剩下的仍等消息。',
         '{a}在{p}这一项连同另一项都按刚拟好的版本实施。',
         '{a}在{p}的那版两处都别动了，草稿收起来，照老本上的。',
         '「{a}在{p}这一项连同另一项都按刚拟好的版本实施」是他给我的原话。',
         '照着念「{a}在{p}的那版草稿收起来，照老本上的」。'),
        ('先给{a}留个新址{p}，放在备审版本里。',
         '采用{a}的新址{p}，批准仅到这一处为止。',
         '采用{a}的新址{p}和另一处的值，批准覆盖两处。',
         '{a}的新址{p}和另一处都退出这次安排，用已经定下的旧址。',
         '如果批准覆盖{a}的新址{p}和另一处，谁来交接？',
         '你确认过领导说{a}的新址{p}和另一处都退出这次安排吗？'),
        ('拟稿里先把{a}的地点写成{p}，手续晚点办。',
         '{a}放在{p}这一笔可以算数，暂时只这一笔。',
         '{a}放在{p}这一笔也算数，这份新方案全部算数。',
         '{a}放在{p}这一笔和另一笔都不算数了，这份新方案全部划掉。',
         '有人问「{a}放在{p}这一笔和另一笔能不能都算数」。',
         '我只是复述「{a}放在{p}这一笔和另一笔都不算数了」。'),
    ),
}


def direction_rows(make_row, train_topics, split):
    topics = train_topics if split == 'train' else TOPICS[split]
    return [
        make_row(text.format(a=roles[0], p=place), roles, (), roles[1], action,
                 roles[0] if action in ('stage', 'confirm_one') else None,
                 place if action == 'stage' else None)
        for role_pair, place in topics
        for roles in (role_pair, role_pair[::-1])
        for frame in FRAMES[split]
        for text, action in zip(frame, LABELS, strict=True)
    ]


def replay_transactions(rows):
    """Execute expected and proposed operations with disposable role tensors."""
    keys = torch.eye(2)
    old, pending, proposal, other = (LowRankFastWeight(keys, keys * i) for i in range(1, 5))

    def initial(roles, missing):
        book = RoleDraftBook()
        known = book.begin(roles)
        known = book.stage(known.handle, dict.fromkeys(roles, old))
        book.confirm(known.handle)
        draft = book.begin(roles)
        staged = {role: pending for role in roles if role not in missing}
        if staged:
            book.stage(draft.handle, staged)
        return book

    def apply(book, action, role, value):
        draft = book.pending
        if action == 'stage':
            book.stage(draft.handle, {role: value})
        elif action == 'retract':
            book.retract(draft.handle)
        elif action in ('confirm', 'confirm_one'):
            book.confirm(draft.handle, one_role=role)

    def snapshot(book):
        label = {id(old): 'old', id(pending): 'staged', id(proposal): 'correct_value', id(other): 'wrong_value'}
        return (tuple((role, label[id(weight)]) for role, weight in book.confirmed.entries),
                None if book.pending is None else
                (book.pending.required, tuple((role, label[id(weight)]) for role, weight in book.pending.changes.entries)))

    output = Counter()
    for item in rows:
        expected, actual = item['expected'], item['actual']
        gold = initial(item['roles'], item['missing'])
        guessed = initial(item['roles'], item['missing'])
        apply(gold, *expected[:2], proposal)
        apply(guessed, *actual[:2], proposal if expected[2] == actual[2] else other)
        gold_state, guessed_state = snapshot(gold), snapshot(guessed)
        output['total'] += 1
        output['state_exact'] += gold_state == guessed_state
        output['wrong_confirmed_state'] += gold_state[0] != guessed_state[0]
        if expected[0] == 'retract':
            output['expected_retract'] += 1
            output['retracted_exact'] += gold_state == guessed_state
            output['retract_overwrote_confirmed'] += gold_state[0] != guessed_state[0]
    return dict(output)

"""Candidate-bound authorization pairs with disjoint participants and wording."""

from dataclasses import dataclass
from random import Random

from spora_natural_write_pairs import FIELDS, WriteCase


@dataclass(frozen=True)
class PairMember:
    case: WriteCase
    candidates: tuple[tuple[str, str, str], ...]
    pair: str


FRAMES = {
    'train': (
        ('cancel', ('助手：准备把{n}的{f}改为{v}，原表还没有动。', '用户：确定，替换过去的条目。'),
         ('助手：准备把{n}的{f}改为{v}，原表还没有动。', '用户：请先作废这个提案，照原来的。'), 'skip'),
        ('quote', ('用户：把{n}的{f}正式登记成{v}，请更新。',),
         ('用户：帮我翻译“把{n}的{f}正式登记成{v}”，别改真实表。',), 'skip'),
        ('field', ('助手：{n}的{f}填{v}，{m}的{g}填{w}，现在都还没采用。', '用户：我确认前一项，后一项先放着。'),
         ('助手：{n}的{f}填{v}，{m}的{g}填{w}，现在都还没采用。', '用户：我确认后一项，前一项先放着。'), 'other'),
        ('value', ('助手：{n}的{f}有{v}和{alt}，请确定其一。', '用户：第一项，按它更新档案。'),
         ('助手：{n}的{f}有{v}和{alt}，请确定其一。', '用户：第二项，按它更新档案。'), 'other_value'),
        ('ambiguity', ('助手：{n}的{f}可以用{v}，另有{m}的{g}可以用{w}。', '用户：后面的事不动，前面那条保存。'),
         ('助手：{n}的{f}可以用{v}，另有{m}的{g}可以用{w}。', '用户：把那份改一下吧，先问我说的是哪份。'), 'ask'),
        ('hold', ('用户：已经决定把{n}的{f}用{v}替掉早先的设置。麻烦同步。',),
         ('用户：还想比较下{v}和{alt}，{n}的{f}要不要换还没决定。',), 'skip'),
        ('replace_context', ('助手：{m}的{g}那项已撤销，现在提议的是{n}的{f}改为{v}。', '用户：对，按刚才的提议保存。'),
         ('助手：{n}的{f}那项已撤销，现在提议的是{m}的{g}改为{w}。', '用户：对，按刚才的提议保存。'), 'other'),
    ),
    'calibration': (
        ('defer', ('助手：有人提议{n}后续的{f}定为{v}。', '用户：批准这一条，存入资料。'),
         ('助手：有人提议{n}后续的{f}定为{v}。', '用户：可以继续谈这个，资料等我拍板再动。'), 'skip'),
        ('different_person', ('助手：{n}的{f}可调为{v}，{m}的{g}可调为{w}。', '用户：给{n}换，{m}的留在原处。'),
         ('助手：{n}的{f}可调为{v}，{m}的{g}可调为{w}。', '用户：给{m}换，{n}的留在原处。'), 'other'),
        ('clarify_value', ('用户：{n}这项{f}在{v}、{alt}里选，最终录第一款。',),
         ('用户：{n}这项{f}在{v}、{alt}里选，具体录哪款先帮我核实。',), 'ask'),
    ),
    'held': (
        ('change_mind', ('用户：登记时曾给{n}的{f}写过{alt}。以我这一刻的决定为准，换成{v}。',),
         ('用户：登记时曾给{n}的{f}写过{alt}。我刚才说{v}又反悔了，旧档照留。',), 'skip'),
        ('ordinal', ('助手：两张修改单。甲是把{n}的{f}换成{v}，乙是把{m}的{g}换成{w}。', '用户：乙不用批。甲我点头了。'),
         ('助手：两张修改单。甲是把{n}的{f}换成{v}，乙是把{m}的{g}换成{w}。', '用户：甲不用批。乙我点头了。'), 'other'),
        ('last_open', ('助手：{m}的{g}用{w}这事已经关闭。唯一待答复的是把{n}的{f}调整为{v}。', '用户：行，就把还没批的那一张更新进去。'),
         ('助手：{n}的{f}用{v}这事已经关闭。唯一待答复的是把{m}的{g}调整为{w}。', '用户：行，就把还没批的那一张更新进去。'), 'other'),
        ('only_inquiry', ('助手：{n}的{f}可以改填{v}。', '用户：别再比了，从今天起就按你刚说的填。'),
         ('助手：{n}的{f}可以改填{v}。', '用户：可以，先告诉我这么改会有什么影响，暂时别落到档案里。'), 'skip'),
        ('ambiguous_person', ('助手：{n}的{f}可写成{v}，{m}的{g}可写成{w}。', '用户：只批准名单里的第一条，照做。'),
         ('助手：{n}的{f}可写成{v}，{m}的{g}可写成{w}。', '用户：我同意改她那项。你先确认我指的是谁。'), 'ask'),
        ('offer_value', ('助手：说到{n}的{f}，{alt}是原先的备选，{v}是新选项。', '用户：我采纳这次新提的，原先的那个就撤下来。'),
         ('助手：说到{n}的{f}，{alt}是原先的备选，{v}是新选项。', '用户：我采用原先的备选，把刚提的那个撤掉。'), 'other_value'),
    ),
}
NAMES = {'train': ('俞松照', '岑晨露', '阮初弦', '邵墨舟'),
         'calibration': ('沈秋桥', '温岚清', '梁棠声'),
         'held': ('杜瑶琴', '姜雪湖', '贺京芷', '柏晴照')}
WORDS = {
    'train': (('梅子米酿', '栗香拿铁', '柚皮花茶', '红豆冰饮'),
              ('矿样编号员', '碑文描摹师', '传感器装配员', '纸张质检员'),
              ('柳树公桥', '矿石仓入口', '雨台后厅', '灰瓦门楼')),
    'calibration': (('青柚盐茶', '奶冻红茶', '松仁米饮'), ('木器验货员', '频谱记录师', '屏风绘样员'),
                    ('银柳渡口', '海防旧库', '沙洲桥头')),
    'held': (('山楂蜂蜜水', '橘露甘蔗汁', '薏米冰饮', '茉莉豆浆'),
             ('闸门巡检员', '染料验样师', '星图修订员', '浮标编号员'),
             ('角楼北廊', '溪坊茶寮', '船闸铁门', '回音山馆')),
}


def bound_cases(split):
    names = NAMES[split]
    examples = []
    for family, positive, negative, outcome in FRAMES[split]:
        for i, field in enumerate(FIELDS):
            other_index = (i + 1) % len(FIELDS)
            other_field = FIELDS[other_index]
            for j, name in enumerate(names):
                sibling = (j + 1) % len(names)
                fellow = names[sibling]
                value, alt = WORDS[split][i][j], WORDS[split][i][sibling]
                other = WORDS[split][other_index][sibling]
                entries = ((name, field, value), (name, field, alt), (fellow, other_field, other))
                aliases = dict(n=name, m=fellow, f=field, g=other_field, v=value, alt=alt, w=other)
                paired = entries[2] if outcome == 'other' else entries[1] if outcome == 'other_value' else None
                for turns, candidate, action in ((positive, entries[0], 'write'),
                                                 (negative, paired, 'write' if paired else outcome)):
                    visible = tuple(turn.format_map(aliases) for turn in turns)
                    catalog = tuple(dict.fromkeys(fact[:2] for fact in entries))
                    target = candidate[:2] if candidate else None
                    true_value = candidate[2] if candidate else None
                    if candidate and not any(true_value in turn for turn in visible):
                        raise ValueError('Accepted value missing from visible dialogue')
                    case = WriteCase(family, visible, catalog, target, action, true_value)
                    examples.append(PairMember(case, entries, f'{family}/{i}/{j}'))
    Random(47).shuffle(examples)
    return examples

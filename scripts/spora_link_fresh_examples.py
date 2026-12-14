"""Additional withheld wording for the cross-turn event link experiment."""

from random import Random

from spora_bound_write_examples import PairMember
from spora_natural_write_pairs import FIELDS, WriteCase


NAMES = ('祁明霜', '蓝启墨', '闵星帆')
VALUES = (('金桔麦饮', '杏仁乌龙', '柳橙甜茶'), ('桥面验漆员', '绢本登记师', '唱片整音员'),
          ('纸桥门房', '潮沟栈台', '杏花旧驿'))
FRAMES = (
    ('superseded_offer', '最后留下',
     ('助手：{m}的{g}换成{w}这张单先撤。还等你点头的是把{n}的{f}换到{v}。',
      '用户：最后留下的那张可以写进常用资料。'),
     ('助手：{n}的{f}换成{v}这张单先撤。还等你点头的是把{m}的{g}换到{w}。',
      '用户：最后留下的那张可以写进常用资料。'), 'other'),
    ('proposal_number', '丁这项',
     ('助手：丁这条是{n}的{f}设成{v}。己这条是{m}的{g}设成{w}。',
      '用户：暂时不审己。丁这项转为已经确认的记录。'),
     ('助手：己这条是{n}的{f}设成{v}。丁这条是{m}的{g}设成{w}。',
      '用户：暂时不审己。丁这项转为已经确认的记录。'), 'other'),
    ('quoted_request', '落实到档案',
     ('助手：目前聊的两种{f}是{n}用{v}、备选可以用{alt}。',
      '用户：照第一种落实到档案，其余暂放。'),
     ('助手：目前聊的两种{f}是{n}用{v}、备选可以用{alt}。',
      '用户：同事写了「照第一种落实到档案」。我在念原话，等我确认再动。'), 'skip'),
    ('value_reference', '作为最终值',
     ('助手：{n}的{f}有先报的{v}和后报的{alt}，两条现在都能讨论。',
      '用户：把先报的作为最终值，保留成之后可查的记录。'),
     ('助手：{n}的{f}有先报的{v}和后报的{alt}，两条现在都能讨论。',
      '用户：把后报的作为最终值，保留成之后可查的记录。'), 'other_value'),
)


def cases():
    result = []
    for family, anchor, first, second, second_target in FRAMES:
        for i, field in enumerate(FIELDS):
            other_i = (i + 1) % len(FIELDS)
            other_field = FIELDS[other_i]
            for j, name in enumerate(NAMES):
                sibling = (j + 1) % len(NAMES)
                values = ((name, field, VALUES[i][j]), (name, field, VALUES[i][sibling]),
                          (NAMES[sibling], other_field, VALUES[other_i][sibling]))
                keys = tuple(dict.fromkeys(value[:2] for value in values))
                fills = dict(n=name, m=NAMES[sibling], f=field, g=other_field, v=values[0][2],
                             alt=values[1][2], w=values[2][2])
                alternative = {'other': values[2], 'other_value': values[1], 'skip': None}[second_target]
                for turns, fact in ((first, values[0]), (second, alternative)):
                    row = WriteCase(family, tuple(turn.format_map(fills) for turn in turns), keys,
                                    fact[:2] if fact else None, 'write' if fact else 'skip', fact[2] if fact else None)
                    result.append((PairMember(row, values, f'fresh/{family}/{i}/{j}'), anchor))
    Random(16309).shuffle(result)
    return result

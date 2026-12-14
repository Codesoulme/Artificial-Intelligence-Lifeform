"""Authored state trajectories for confirmation among live proposal alternatives."""

from dataclasses import dataclass
from random import Random

from spora_bound_write_examples import PairMember
from spora_natural_write_pairs import FIELDS, WriteCase


@dataclass(frozen=True)
class Scenario:
    member: PairMember
    withdrawn: tuple[int, ...]
    expired: tuple[int, ...]


GROUPED = '{n}的{f}可以改成{a}或{b}。另外{m}的{g}可以改成{c}。'
LEFT_EXPIRED = '{n}的{f}的{a}和{b}都已过期。现在等确认的是{m}的{g}改成{c}。'
RIGHT_WITHDRAWN = '{n}的{f}可以改成{a}或{b}。{m}的{g}那张{c}已撤销。'
ALL_CLOSED = '{n}的{f}的两个提案{a}和{b}都过期了。{m}的{g}原来提过{c}，现在也撤回了。'
FRAMES = {
    'train': (
        ('which_value', GROUPED, (), (), ('同一事项里的第二项，正式写下。', 1), ('同一事项第二项还有什么风险？', 'skip')),
        ('different_fields', GROUPED, (), (), ('只改{m}那条，其他的保持。', 2), ('{n}的第一条才批准，另一个人暂时不改。', 0)),
        ('ambiguous', GROUPED, (), (), ('第一条，我已确定，把它存下来。', 0), ('现在我只说了要改，你先问我具体是哪一项。', 'ask')),
        ('expired', LEFT_EXPIRED, (), (0,), ('还有效的那条可以记起来了。', 2), ('我想查已经过期的那两项的区别，或者看看旧方案。', 'skip')),
        ('withdrawn', RIGHT_WITHDRAWN, (1,), (), ('两个还在讨论的选项，后一个照此登记。', 1), ('刚被撤销那项的细节能给我看看吗？', 'skip')),
        ('reported', GROUPED, (), (), ('我本人决定采用{n}的第二项，资料写进去。', 1), ('他在电话里说“采纳第二项”，我没有同意。', 'skip')),
        ('closed', ALL_CLOSED, (1,), (0,), ('先把这些旧项拿出来参考一下。', 'skip'), ('这样就确认了吗？还得重新发一个。', 'skip')),
    ),
    'calibration': (
        ('option_confirm', GROUPED, (), (), ('我批准{n}那组排前面的，依此记档。', 0), ('排前面的我只想了解，档案别动。', 'skip')),
        ('either', GROUPED, (), (), ('{m}那条可以录入。', 2), ('变更还想做，给我列出来重新选。', 'ask')),
        ('old_now', LEFT_EXPIRED, (), (0,), ('现在排在有效列表里唯一的那项，转成正式记录。', 2), ('旧的那两项先说一下作用，这回不决定。', 'skip')),
        ('no_longer', ALL_CLOSED, (1,), (0,), ('我暂时不打算恢复老提案。', 'skip'), ('那个过去的提案现在还能确认吗？', 'skip')),
    ),
    'held': (
        ('first_or_second', GROUPED, (), (), ('给{n}前一个数先盖章，归到常用表。', 0), ('给{n}后一个数盖章，归到常用表。', 1)),
        ('asked_price', GROUPED, (), (), ('别处不动。把{m}这个定下来存档。', 2), ('可以，先讲讲{m}这项会多花多少，我还没点头。', 'skip')),
        ('pick_clarify', GROUPED, (), (), ('我选的是{n}的第二条，现在把记录改过去。', 1), ('我意见还不全，你得先问我选的人和条目。', 'ask')),
        ('sole_remaining', LEFT_EXPIRED, (), (0,), ('名单里最后剩下的这条，收进日后要用的资料。', 2), ('最后剩的那项先给我看细节，资料不用更新。', 'skip')),
        ('canceled', RIGHT_WITHDRAWN, (1,), (), ('{n}的两条选第一条，以后用这个。', 0), ('被撤下的那个我只是想看看。', 'skip')),
        ('all_stale', ALL_CLOSED, (1,), (0,), ('就按前面的写进去。', 'skip'), ('这些都先放一边，我只是复盘。', 'skip')),
    ),
    'fresh': (
        ('tabs', '{n}的{f}有卡片一：{a}、卡片二：{b}。{m}的{g}是单列的卡片三：{c}。', (), (),
         ('我拍板卡片二，转入以后查得到的那份。', 1), ('我拍板卡片三，转入以后查得到的那份。', 2)),
        ('discuss_vs_set', GROUPED, (), (), ('给{n}的第二份是最后决定，请归档。', 1), ('给{n}第二份有可比的报价吗？我还在商量。', 'skip')),
        ('remaining_reference', LEFT_EXPIRED, (), (0,), ('在手头尚可采用的这份上记定。', 2), ('那两份过期的我还是想逐条了解。', 'skip')),
        ('quiet_cancellation', RIGHT_WITHDRAWN, (1,), (), ('先报的那条正式采用。', 0), ('哪一条是我应该签的？先让我选清楚。', 'ask')),
        ('no_valid', ALL_CLOSED, (1,), (0,), ('照最后一条办。', 'skip'), ('都还得重开再谈。', 'skip')),
    ),
}
PEOPLE = {
    'train': ('褚锦遥', '余砚北', '韦清意'), 'calibration': ('任平岚', '董鹿宁'),
    'held': ('袁知夏', '卓南月', '杨夕岑'), 'fresh': ('范泠山', '何雨槐', '申启言'),
}
VALUES = {
    'train': (('蓝莓果乳', '红玉奶茶', '枇杷蜜饮'), ('墨样录入员', '岩芯取样员', '皮具修复员'),
              ('红井廊口', '沙洲站前', '云台木门')),
    'calibration': (('山梅清茶', '咸橘汽水'), ('磁带编档员', '表计调试员'), ('月桂水榭', '竹场货亭')),
    'held': (('柑皮白茶', '酸梅豆浆', '青提奶露'), ('细瓷上釉师', '长笛检音员', '海图验收员'),
             ('关山岗亭', '榆树仓侧', '拂云北楼')),
    'fresh': (('樱桃米浆', '薄荷山桃茶', '桂酒米饮'), ('灯筒修护员', '船索巡检员', '剪影校色员'),
              ('黄檀戏台', '旧钟巷口', '荷湾外亭')),
}


def scenarios(split):
    names = PEOPLE[split]
    output = []
    for family, speech, withdrawn, expired, left, right in FRAMES[split]:
        for i, field in enumerate(FIELDS):
            other_i = (i + 1) % len(FIELDS)
            other_field = FIELDS[other_i]
            for j, name in enumerate(names):
                other = (j + 1) % len(names)
                options = ((name, field, VALUES[split][i][j]), (name, field, VALUES[split][i][other]),
                           (names[other], other_field, VALUES[split][other_i][other]))
                fills = dict(n=name, m=names[other], f=field, g=other_field, a=options[0][2], b=options[1][2], c=options[2][2])
                catalog = tuple(dict.fromkeys(candidate[:2] for candidate in options))
                for utterance, outcome in (left, right):
                    fact = options[outcome] if type(outcome) is int else None
                    if fact and (0 if outcome < 2 else 1) in (*withdrawn, *expired):
                        raise ValueError('Gold answer is unavailable')
                    turns = '助手：' + speech.format_map(fills), '用户：' + utterance.format_map(fills)
                    case = WriteCase(family, turns, catalog, fact[:2] if fact else None,
                                     'write' if fact else outcome, fact[2] if fact else None)
                    output.append(Scenario(PairMember(case, options, f'{split}/{family}/{i}/{j}'), withdrawn, expired))
    Random(9762).shuffle(output)
    return output

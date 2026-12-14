"""Authored contrast pairs for the SPORA natural-write experiment."""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class WriteCase:
    family: str
    turns: tuple[str, ...]
    catalog: tuple[tuple[str, str], ...]
    target: tuple[str, str] | None
    action: str
    value: str | None


FIELDS = ('饮品', '岗位', '会合地点')
SCENES = {
    'train': (
        ('explicit', ('用户：{n}的{f}原来是{other}，资料以后填{v}。',),
         ('用户：{n}的{f}原来是{other}，资料以后或许填{v}，先不填。',), 'skip'),
        ('accepted', ('助手：{n}的{f}换成{v}？', '用户：确认，用这个替换。'),
         ('助手：{n}的{f}换成{v}？', '用户：只是看看，没说要换。'), 'skip'),
        ('conditional', ('用户：{n}的{f}改成{v}已经定了，请更新。',),
         ('用户：等再商量一下，{n}的{f}真改成{v}了我再通知你。',), 'skip'),
        ('choice', ('用户：{n}的{f}有{v}和{other}两个选项。', '用户：用{v}，请你记下新值。'),
         ('用户：{n}的{f}有{v}和{other}两个选项。', '用户：我要重新登记，先问我选哪个。'), 'ask'),
        ('subject', ('用户：给{n}换一下{f}，已经确定是{v}。',),
         ('用户：给{long}换一下{f}，已经确定是{v}。',), 'unbound'),
        ('reported', ('用户：{m}的{f}暂时还是{other}。{n}已经确定用{v}，更新{n}的{f}。',),
         ('用户：把“{m}的{f}暂时还是{other}。{n}已经确定用{v}，更新{n}的{f}”念一遍。',), 'skip'),
        ('correction', ('用户：{n}的{f}换成{other}，说错了，实际要登记的是{v}。',),
         ('用户：{n}的{f}换成{other}，说错了，{v}也不对，先撤回。',), 'skip'),
    ),
    'calibration': (
        ('voice', ('助手：刚刚谈的是{n}的{f}，拟用{v}。', '用户：我核过了，照此录入。'),
         ('助手：刚刚谈的是{n}的{f}，拟用{v}。', '用户：我再核对，暂缓录入。'), 'skip'),
        ('which', ('用户：这两项写在一起了，{n}的{f}应该改记{v}，{other}划掉。',),
         ('用户：这两项写在一起了，{n}的{f}要改，{v}和{other}请先问我是哪个。',), 'ask'),
        ('unknown', ('用户：有条变更，{n}今后登记的{f}是{v}，照办。',),
         ('用户：有条变更，{long}今后登记的{f}是{v}，照办。',), 'unbound'),
    ),
    'held': (
        ('recap', ('助手：要把{v}录成{n}新的{f}吗？', '用户：已经拍板了，表上就这样填。'),
         ('助手：要把{v}录成{n}新的{f}吗？', '用户：没有拍板，只是先聊到这里。'), 'skip'),
        ('two_clauses', ('用户：顺带说一声，{m}的{f}临时用{other}，以后{n}的{f}得登记为{v}。',),
         ('用户：顺带说一声，{m}的{f}临时用{other}，{n}用的{v}也只限今天。',), 'skip'),
        ('long_name', ('用户：这份变更单别搞混，{n}的{f}现行值写{v}，旧条目保留。',),
         ('用户：这份变更单别搞混，{long}的{f}现行值写{v}，旧条目保留。',), 'unbound'),
        ('selection', ('用户：先讨论{n}的{f}，可选的是{v}和{other}。', '用户：上一项，录进去吧。'),
         ('用户：先讨论{n}的{f}，可选的是{v}和{other}。', '用户：要录，但得让我再选一次。'), 'ask'),
    ),
}
PEOPLE = {
    'train': ('乔砚舟', '杜含章', '薛寒竹', '翁琳秋', '滕映池', '荣暮华'),
    'calibration': ('严檀雨', '陶水音', '康澄松'),
    'held': ('韩照溪', '罗望池', '窦青葵', '向观南'),
}
VALUES = {
    'train': (('雪梨苏打', '青梅气泡水', '燕麦可可', '桑葚茶', '姜枣饮', '黑豆浆'),
              ('量具调试员', '绿化巡护员', '桥洞测绘员', '药材分拣员', '版式校对员', '炉温记录员'),
              ('西堤仓门', '青竹水榭', '藏书库东门', '老电台楼下', '映河码头', '沉船展厅')),
    'calibration': (('冷泡龙井', '橙花米乳', '红枣豆奶'), ('丝网印刷员', '风机装配员', '标本编册员'),
                    ('南门水井', '燕尾廊桥', '工坊侧厅')),
    'held': (('紫苏柑橘茶', '咸柠七', '豆蔻拿铁', '木瓜米浆'),
             ('壁画维护员', '光纤熔接师', '船舱稽验员', '介质检验员'),
             ('兰台车库', '白栎亭背面', '纸坊石桥', '九号塔楼')),
}


def contrast_cases(split):
    people, values = PEOPLE[split], VALUES[split]
    cases = []
    for family, positive, negative, outcome in SCENES[split]:
        for field, words in zip(FIELDS, values, strict=True):
            for index, name in enumerate(people):
                sibling = (index + 1) % len(people)
                other_field = FIELDS[(FIELDS.index(field) + 1) % len(FIELDS)]
                target = name, field
                catalog = (target, (people[sibling], field), (name, other_field))
                value = words[index]
                context = dict(n=name, long=name + '晚', m=people[sibling], f=field,
                               v=value, other=words[sibling])
                for turns, action in ((positive, 'write'), (negative, outcome)):
                    matched = None if action == 'unbound' else target
                    cases.append(WriteCase(family, tuple(t.format_map(context) for t in turns), catalog,
                                           matched, 'skip' if action == 'unbound' else action,
                                           value if matched else None))
    Random(82671).shuffle(cases)
    return cases

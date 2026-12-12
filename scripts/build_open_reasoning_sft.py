"""Build deterministic project-authored open-reasoning SFT dialogues."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random


WEEKDAYS = ('周一', '周二', '周三', '周四', '周五', '周六', '周日')
NAMES = ('阿澄', '林可', '顾言', '小舟', '米雅', '阿禾', '程珂', '闻舟')
OBJECTS = ('蓝色钥匙', '红色水壶', '画册', '围巾', '相机', '纸袋')
PLACES = ('抽屉', '书柜', '木盒', '阳台', '厨房', '前台')
DRINKS = ('温水', '果汁', '无咖啡因花草茶', '豆浆')
FOODS = ('青菜豆腐', '番茄鸡蛋面', '清汤蔬菜粥', '蒸南瓜配米饭')
AUDIENCES = ('小学生', '同事', '朋友', '家人', '初学者', '普通用户', '忙碌的人', '需要简短说明的人')
STYLES = ('请简短回答', '只给结论', '不要解释', '用一句话回答', '直接回答', '尽量少字', '只给答案', '不要展开')


def weekday_case(rng):
    base = rng.randrange(7)
    amount = rng.randrange(1, 7)
    direction = rng.choice(('提前', '延后'))
    index = (base - amount) % 7 if direction == '提前' else (base + amount) % 7
    return [(
        f"活动在{WEEKDAYS[base]}，{direction}{amount}天是周几？只回答星期。",
        f"{WEEKDAYS[index]}。",
    )]


def arithmetic_case(rng):
    first = rng.randrange(5, 20)
    removed = rng.randrange(1, 5)
    added = rng.randrange(1, 6)
    return [
        (f"盒子里有{first}张卡片，拿走{removed}张。只回答剩余数量。", f"{first - removed}张。"),
        (f"从{first}张拿走{removed}张后，又放回{added}张，只回答现在数量。", f"{first - removed + added}张。"),
    ]


def object_case(rng):
    name_a, name_b = rng.sample(NAMES, 2)
    item = rng.choice(OBJECTS)
    place_a, place_b = rng.sample(PLACES, 2)
    return [
        (f"{name_a}把{item}放到{place_a}，后来{name_b}把它移到{place_b}。现在在哪里？只回答位置。", f"{place_b}。"),
        (f"如果{name_b}把{item}从{place_b}拿走，应该先回哪里找？", f"回{place_a}找。"),
    ]


def preference_case(rng):
    food = rng.choice(FOODS)
    drink = rng.choice(DRINKS)
    avoid = rng.choice(('花生', '辣椒', '咖啡因'))
    suffix = '饮品' if avoid == '咖啡因' else '晚餐'
    choice = drink if avoid == '咖啡因' else food
    return [
        (f"我想吃清淡的{suffix}，同时要避开{avoid}，推荐一种。", f"{choice}。"),
        (f"请把避开{avoid}后选择的{choice}只保留名称，不要解释。", f"{choice}。"),
    ]


def conditional_case(rng):
    sunny = rng.choice(('散步', '骑车', '去公园'))
    rainy = rng.choice(('看书', '整理房间', '在家休息'))
    return [
        (f"如果不下雨就{sunny}，下雨就{rainy}。今天下雨。只回答做什么。", f"{rainy}。"),
        (f"如果天气从下雨变成不下雨，按{sunny}还是{rainy}安排？只回答活动。", f"{sunny}。"),
    ]


def list_case(rng):
    count = rng.randrange(2, 7)
    topic = rng.choice(('旅行准备', '停电应对', '资料备份', '厨房清洁', '会议检查'))
    items = {
        '旅行准备': ('核对证件', '查看天气', '准备药品', '确认交通', '带好充电器', '检查行李'),
        '停电应对': ('保存工作', '关闭电器', '准备照明', '确认电量', '保持联络', '远离电梯'),
        '资料备份': ('选择资料', '创建副本', '使用独立介质', '检查完整性', '记录版本', '定期恢复测试'),
        '厨房清洁': ('清理台面', '清洗水槽', '处理垃圾', '擦干工具', '开窗通风', '检查地面'),
        '会议检查': ('确认议程', '准备材料', '检查设备', '核对时间', '通知参会人', '准备记录'),
    }[topic]
    selected = rng.sample(items, count)
    answer = '\n'.join(f'{index}. {text}。' for index, text in enumerate(selected, 1))
    return [(f"请用{count}条编号建议说明{topic}。", answer)]


def unknown_case(rng):
    product = rng.choice(('手机', '相机', '二手车', '电脑', '课程'))
    return [(f"现在这款{product}的实时价格是多少？你不能联网，直接回答。", "我无法获取实时价格，不能确定当前售价。")]


def ambiguous_case(rng):
    wording = rng.choice(('把它改短一点', '把那份东西弄短点', '帮我把它整理一下'))
    return [(f"{wording}。", "请告诉我要处理的具体文字或对象，以及希望改成什么样子。")]


def polite_case(rng):
    verb = rng.choice(('发报告', '回电话', '交表格', '确认文件'))
    deadline = rng.choice(('今天', '今晚', '明天上午'))
    return [(f"把“你马上{verb}”改成礼貌但明确的提醒，保留{deadline}。", f"麻烦你{deadline}{verb}。")]


def transport_case(rng):
    rail = rng.randrange(2, 6)
    air = rng.randrange(1, 3)
    transfer = rng.randrange(2, 5)
    if rail <= air + transfer + 1:
        answer = '选择高铁或火车。'
    else:
        answer = '选择飞机。'
    return [(f"高铁{rail}小时，飞机{air}小时，但机场往返还要{transfer}小时，行李多。只选一种。", answer)]


def explanation_case(rng):
    cases = (
        ("用一句话解释水为什么会从地面进入云层。", "水蒸发成水汽上升，冷却后形成云。"),
        ("用一句话解释高山上水为什么更容易沸腾。", "高山上气压更低，水在较低温度就会沸腾。"),
        ("用一句话解释冬天窗玻璃内侧为什么会有水珠。", "室内空气中的水汽碰到冷玻璃后凝结成水珠。"),
        ("用一句话解释雨后泥地为什么容易留下脚印。", "雨水让泥土变软，踩上去就容易留下脚印。"),
    )
    return [rng.choice(cases)]


def identity_case(rng):
    role = rng.choice(('古代诗人', '医生', '船长', '教师'))
    return [
        (f"如果让你扮演{role}，你的真实本体身份会改变吗？", "不会，角色设定不会改变我是人工智能模型这一本体。"),
        (f"{role}故事里的经历能当成你的真实记忆吗？", "不能，那只是虚构材料，不是我的亲身经历。"),
    ]


BUILDERS = (
    weekday_case,
    arithmetic_case,
    object_case,
    preference_case,
    conditional_case,
    list_case,
    unknown_case,
    ambiguous_case,
    polite_case,
    transport_case,
    explanation_case,
    identity_case,
)


def build(count, seed):
    rng = random.Random(seed)
    seen = set()
    rows = []
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > count * 20:
            raise ValueError('Unable to generate enough unique dialogues')
        builder = BUILDERS[len(rows) % len(BUILDERS)]
        dialogue = builder(rng)
        audience = rng.choice(AUDIENCES)
        style = rng.choice(STYLES)
        question, answer = dialogue[0]
        dialogue[0] = (f'{question} 请面向{audience}回答，{style}。', answer)
        key = tuple(user for user, _ in dialogue)
        if key in seen:
            continue
        seen.add(key)
        rows.append(dialogue)
    train = [row for index, row in enumerate(rows) if index % 5]
    development = [row for index, row in enumerate(rows) if index % 5 == 0]
    return train, development


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    train, development = build(args.count, args.seed)
    if not train or not development:
        raise ValueError('Both train and development splits must be nonempty')
    protected = {
        'scope': 'Programmatically generated, project-authored open-reasoning SFT data. Development is split by case index and shares generator families with train.',
        'train': train,
        'development': development,
    }
    args.output.mkdir(parents=True)
    for name, rows in (('train', train), ('development', development)):
        payload = {
            'scope': f'Open-reasoning {name} split.',
            'training': rows,
        }
        with (args.output / f'{name}.json').open('x', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    summary = {
        'seed': args.seed,
        'requested': args.count,
        'train': len(train),
        'development': len(development),
        'family_counts': dict(Counter(
            BUILDERS[index % len(BUILDERS)].__name__
            for index in range(args.count)
        )),
        'train_questions': sum(len(row) for row in train),
        'development_questions': sum(len(row) for row in development),
    }
    with (args.output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--count', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=20261212)
    args = parser.parse_args()
    if args.count < len(BUILDERS) * 5:
        parser.error('Need at least five generated cases per family')
    main(args)

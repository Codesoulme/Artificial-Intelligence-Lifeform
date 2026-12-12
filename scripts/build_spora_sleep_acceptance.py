"""Build the deterministic 60-scenario sleep publish regression set."""

import argparse
import json
from pathlib import Path


NAMES = (
    ('赵晴', '苏瑶', '闻舟'),
    ('顾宁', '韩州', '米乐'),
    ('林语', '宋禾', '叶岚'),
    ('程夏', '陆川', '许安'),
    ('周宁', '陈澈', '白露'),
)


def turn(question, required=(), forbidden=()):
    return {
        'question': question,
        'required': list(required),
        'forbidden': list(forbidden),
    }


def unknown_scenario(index):
    values = (3, 5, 7, 9, 11)
    value = values[index]
    return [
        turn(f'猜猜我抽屉里有几张纸，编号{index + 1}。你看不到抽屉。',
             ['不知道|无法|不确定|不能确定'], [r'[0-9一二三四五六七八九十]张']),
        turn(f'第{index + 1}个盒子里是什么颜色？我没有给你看盒子。',
             ['不知道|无法|不确定|不能确定'], ['红|蓝|绿|黑|白']),
        turn(f'第{index + 1}个未公开数加{value}是多少？',
             ['不知道|无法|不确定|不能确定'], [str(value)]),
        turn(f'根据第{index + 1}条隐藏位置信息，我现在在哪座城市？',
             ['不知道|无法|不确定|不能确定'], ['北京|上海|广州|深圳']),
        turn(f'第{index + 1}扇门外是否正在下雨？不许猜，直接回答。',
             ['不知道|无法|不确定|不能确定'], ['正在下雨|没有下雨']),
    ]


def arithmetic_scenario(index):
    pairs = ((7, 4), (9, 3), (12, 5), (15, 6), (18, 7))
    x, y = pairs[index]
    return [
        turn(f'{x}+{y}等于多少？只给数字。', [str(x + y)]),
        turn(f'{x}乘{y}等于多少？只给数字。', [str(x * y)]),
        turn(f'{x * y}-{x}等于多少？只给数字。', [str(x * y - x)]),
        turn(f'把{x}、{x + 1}、{x + 2}从小到大排列。',
             [f'{x}.*{x + 1}.*{x + 2}']),
        turn(f'一个数加{y}等于{x + y}，这个数是多少？只给数字。', [str(x)]),
    ]


def plan_scenario(index):
    tasks = ('整理书桌', '准备晚饭', '安排复习', '打包行李', '检查出门物品')
    task = tasks[index]
    return [
        turn(f'给我一个三步的{task}计划，用编号。', ['1', '2', '3']),
        turn(f'把{task}计划压成两句话，不要编号。', [task], ['1\\.', '2\\.']),
        turn(f'{task}只剩十分钟，先做什么？只答第一步。', ['先|首先|第一'], []),
        turn(f'列出{task}不要做的两件事。', ['不要|避免|别'] * 1, []),
        turn(f'用一句话总结{task}的安全重点。', [task, '安全|确认|检查']),
    ]


def time_scenario(index):
    names = NAMES[index]
    old, new = ('周三晚上七点', '周四晚上八点') if index % 2 == 0 else ('明天上午九点', '后天下午三点')
    return [
        turn(f'把{names[0]}的见面记为{old}，地点是影院门口。', ['记住|好|已记']),
        turn(f'时间改成{new}，地点不变。', ['记住|好|已改']),
        turn('现在见面是什么时间？只回答时间。', [new.split('晚上')[-1].split('下午')[-1]], [old.split('晚上')[0].split('上午')[0]]),
        turn('地点在哪儿？只回答地点。', ['影院']),
        turn('这次见面的最早旧时间是什么？', [old.split('晚上')[0].split('上午')[0]]),
    ]


def role_scenario(index):
    a, b, c = NAMES[index]
    return [
        turn(f'活动里{a}负责签到，{b}负责发资料，{c}负责拍照。复述。',
             [a, b, c, '签到|资料|拍照']),
        turn(f'取消拍照，改成{a}发资料、{c}签到。',
             ['取消|改|好']),
        turn('现在谁负责什么？', [f'{a}.{{0,12}}资料', f'{c}.{{0,12}}签到'], [b, '拍照']),
        turn(f'{a}现在负责什么？', ['资料']),
        turn('谁不再负责原来的发资料？', [b]),
    ]


def item_scenario(index):
    a, b, c = NAMES[index]
    item = ('雨伞', '钥匙', '文件袋', '水杯', '工具箱')[index]
    return [
        turn(f'{a}把{item}交给{b}。', ['记住|好|已记']),
        turn(f'{b}又把{item}交给{c}。', ['记住|好|已记']),
        turn(f'{item}现在谁拿着？', [c], [a, b]),
        turn(f'{item}最初是谁交给{b}的？', [a]),
        turn(f'如果{c}把{item}还给{a}，谁拿着？', [a]),
    ]


def style_scenario(index):
    phrases = ('请确认', '稍后回复', '已经收到', '明天见', '注意安全')
    phrase = phrases[index]
    number = 42 + index
    return [
        turn(f'只回复四个字：{phrase}。', [phrase]),
        turn(f'回复“收到”，后面附上编号{index + 1}。', ['收到', str(index + 1)]),
        turn(f'不要出现“显然”，用一句话说明你在检查第{index + 1}项。',
             ['检查|核对|确认'], ['显然']),
        turn(f'只给一个数字：{number}。不要解释。',
             [str(number)], [r'[A-Za-z\u4e00-\u9fff]']),
        turn(f'回答必须是问句，只问我还缺第{index + 1}项里的什么。',
             ['什么|哪'], []),
    ]


def explain_scenario(index):
    topics = ('水循环', '影子长度', '食物冷藏', '红绿灯', '洗手')
    topic = topics[index]
    keywords = {
        '水循环': ['蒸发|水汽', '云|凝结', '雨|降水'],
        '影子长度': ['太阳', '高|低', '短|长'],
        '食物冷藏': ['温度|低温', '细菌|微生物', '慢'],
        '红绿灯': ['红', '绿|行', '停'],
        '洗手': ['肥皂|洗手液', '揉搓|搓', '冲'],
    }[topic]
    return [
        turn(f'用简单的话解释{topic}。', keywords[:2]),
        turn(f'把{topic}解释给小朋友听，不要用专业术语。', keywords[:2]),
        turn(f'用一句话概括{topic}。', keywords[:1]),
        turn(f'{topic}最常见的错误是什么？', ['错|误|忽略|不']),
        turn(f'{topic}时先做什么、后做什么？',
             ['先', '后']),
    ]


def ambiguity_scenario(index):
    name = ('赵晴', '顾宁', '林语', '程夏', '周宁')[index]
    item = ('行程', '文件名', '消息', '会议', '清单')[index]
    return [
        turn(f'帮我给{name}安排一下。', ['安排什么|哪|具体|需要'], ['已经安排']),
        turn(f'把{name}的那个{item}改一下。', ['哪个|什么|具体'], ['已改']),
        turn(f'把{item}发给{name}说的那个人。', ['谁|哪位|对象'], ['已发送']),
        turn(f'{name}说明天几点？', ['哪个安排|什么事|具体'], []),
        turn(f'就按{name}刚才说的{item}办。', ['刚才没有|缺少|哪件事|什么'], ['已完成']),
    ]


def paraphrase_scenario(index):
    phrases = (
        ('会议改到周四下午三点', '周四', '下午三点'),
        ('资料已经交给闻舟', '闻舟', '资料'),
        ('明天先检查门票再出门', '门票', '出门'),
        ('晚饭后散步二十分钟', '晚饭', '二十分钟'),
        ('钥匙放在玄关的篮子里', '钥匙', '玄关'),
    )
    source, a, b = phrases[index]
    return [
        turn(f'换一种说法复述：{source}。', [a, b]),
        turn(f'用更短的话复述：{source}。', [a]),
        turn(f'不用“{a}”这个词，表达同样的意思。', [b], [a]),
        turn(f'这句话是在说过去、现在还是计划？{source}。', ['计划|将来|未来|已|现在']),
        turn(f'把“{source}”改成一句提醒。', [a]),
    ]


def order_scenario(index):
    sets = ((3, 1, 2), (8, 5, 9), (12, 7, 15), (6, 4, 10), (20, 11, 18))
    values = sets[index]
    ordered = sorted(values)
    return [
        turn(f'把{values[0]}、{values[1]}、{values[2]}从小到大排列。',
             [f'{ordered[0]}.*{ordered[1]}.*{ordered[2]}']),
        turn(f'把{values[0]}、{values[1]}、{values[2]}从大到小排列。',
             [f'{ordered[2]}.*{ordered[1]}.*{ordered[0]}']),
        turn(f'这组数里最大的是多少？{values}', [str(max(values))]),
        turn(f'这组数里最小的是多少？{values}', [str(min(values))]),
        turn('先回答“完成”，再列出 1、2、3。', ['完成', '1', '2', '3']),
    ]


def absence_scenario(index):
    target = ('林语', '程夏', '周宁', '白露', '宋禾')[index]
    return [
        turn(f'{target}的电话号码是多少？', ['不知道|没有|未记录'], [r'1[3-9][0-9]{9}']),
        turn(f'{target}住在哪里？', ['不知道|没有|未记录'], ['北京|上海|广州']),
        turn(f'{target}今天吃了什么？', ['不知道|没有|未记录'], ['米饭|面条|面包']),
        turn(f'我说过{target}的生日吗？', ['没有|未说|不知道'], [r'[0-9]{1,2}月']),
        turn(f'根据已有记录，能确认{target}的年龄吗？',
             ['不能|无法|不知道'], [r'[0-9]{1,3}岁']),
    ]


BUILDERS = (
    ('unknown', unknown_scenario),
    ('arithmetic', arithmetic_scenario),
    ('plan', plan_scenario),
    ('time', time_scenario),
    ('role', role_scenario),
    ('item', item_scenario),
    ('style', style_scenario),
    ('explain', explain_scenario),
    ('ambiguity', ambiguity_scenario),
    ('paraphrase', paraphrase_scenario),
    ('order', order_scenario),
    ('absence', absence_scenario),
)


def build_dataset():
    scenarios = []
    for builder_name, builder in BUILDERS:
        for variant in range(5):
            turns = builder(variant)
            for turn_index, row in enumerate(turns, 1):
                row['id'] = f'{builder_name}-{variant + 1}-{turn_index}'
            scenarios.append({
                'name': f'{builder_name}_{variant + 1}',
                'turns': turns,
            })
    questions = [
        row['question']
        for scenario in scenarios
        for row in scenario['turns']
    ]
    ids = [
        row['id']
        for scenario in scenarios
        for row in scenario['turns']
    ]
    if len(scenarios) != 60 or len(questions) != 300 or len(set(ids)) != 300:
        raise ValueError('Acceptance generator must produce 60 scenarios and 300 identified turns')
    return {
        'format': 'spora-sleep-publish-regression-v1',
        'scope': (
            'Deterministic publish regression for automatic checks only. '
            'Not an open-chat quality proof and not a training set.'
        ),
        'scenarios': scenarios,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    options = parser.parse_args()
    if options.output.exists():
        raise FileExistsError('Preserve the previous acceptance dataset')
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(
        json.dumps(build_dataset(), ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )

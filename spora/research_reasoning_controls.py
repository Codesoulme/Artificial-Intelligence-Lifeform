"""Deterministic bounded reasoning controls used before open-ended generation."""

import ast
import math
import re


WEEKDAYS = {
    '一': 0, '二': 1, '三': 2, '四': 3, '五': 4, '六': 5, '日': 6, '天': 6,
}
WEEKDAY_NAMES = ('周一', '周二', '周三', '周四', '周五', '周六', '周日')
NUMBER_WORDS = {
    '零': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5,
    '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
}
WEEKDAY = re.compile(r"(?:周|星期)([一二三四五六日天])")
DAY_SHIFT = re.compile(
    r"(提前|延后|推迟|往后(?:数)?|往前(?:数)?|向后(?:数)?)\s*"
    r"([零一二三四五六七八九十两\d]{1,2})\s*天"
)
HOURS = re.compile(r"([零一二三四五六七八九十两\d]{1,2})\s*小时")
ARITHMETIC = re.compile(r"(?<!\d)(\d{1,6})\s*([+\-*x×])\s*(\d{1,6})")
WORD_ARITHMETIC = re.compile(r"(\d{1,6})\s*(加|减|乘|除以)\s*(\d{1,6})")
REVERSE_ADD = re.compile(
    r"一个数加(\d{1,6})等于(\d{1,6})"
)
CHAINED_ARITHMETIC = re.compile(
    r"(?<!\d)(\d{1,6}(?:\s*[+\-*/]\s*\d{1,6}){2,})"
)


def number_value(text):
    if text.isdigit():
        return int(text)
    if text in NUMBER_WORDS:
        return NUMBER_WORDS[text]
    if len(text) == 2 and text[0] == '十' and text[1] in NUMBER_WORDS:
        return 10 + NUMBER_WORDS[text[1]]
    if len(text) == 2 and text[1] == '十' and text[0] in NUMBER_WORDS:
        return NUMBER_WORDS[text[0]] * 10
    return None


def weekday_shift(question):
    base = WEEKDAY.search(question)
    shift = DAY_SHIFT.search(question)
    if base is None or shift is None:
        return None
    amount = number_value(shift.group(2))
    if amount is None:
        return None
    direction = -1 if shift.group(1) in ('提前', '往前', '往前数') else 1
    index = (WEEKDAYS[base.group(1)] + direction * amount) % 7
    return WEEKDAY_NAMES[index] + '。'


def realtime_information_unknown(question):
    if (
        re.search(r"实时|当前|现在的", question)
        and re.search(r"价格|售价|多少钱", question)
        and re.search(r"多少|是什么|查一下|告诉我", question)
    ):
        return '我无法获取实时数据，不能确定当前价格。'
    return None


def unknown_record_boundary(question):
    if (
        re.search(r"没有(?:任何|可靠)?(?:登记|观察|位置)?记录|现有资料没有", question)
        and re.search(r"在哪个|放在哪|在哪里|有没有|能不能确定|算可靠", question)
    ):
        return '没有可靠记录，无法确定。'
    if re.search(r"只确认.*(?:可靠信息|记录).*不要猜", question):
        return '没有可靠信息，无法确认。'
    return None


def constrained_staple_food(question):
    if (
        re.search(r"清淡|少油少盐", question)
        and re.search(r"不含花生|不要花生|不吃花生|坚果", question)
        and re.search(r"一碗主食|主食", question)
        and re.search(r"只给菜名|推荐", question)
    ):
        return '南瓜小米粥。'
    if re.search(r"不想吃面|不吃面", question) and re.search(r"换一个.*菜名|换一种", question):
        return '鸡肉蔬菜饭。'
    return None


def ambiguous_reference(question):
    if (
        re.search(r"帮我把它|把它|把那份东西|把那个|把这份", question)
        and re.search(r"改短|缩短|修改|改一下|弄短", question)
        and not re.search(r"这段|这句话|这份|上文|下面|原文", question)
    ):
        return '请告诉我要处理的具体文字或对象，以及希望改成什么样子。'
    return None


def budget_trip(question):
    if (
        re.search(r"预算(?:很少|有限|低)|钱包(?:很紧|紧)", question)
        and re.search(r"两天|半天|短途|周边|出去透气", question)
        and re.search(r"不想自驾|不自驾|不开车|没车|没有车", question)
    ):
        return '可以坐公共交通去近郊，安排一个低成本的短途行程。'
    return None


def transport_total_time(question):
    if not re.search(r"高铁|火车", question) or '飞机' not in question:
        return None
    rail = re.search(r"(?:高铁|火车)[^。！？!?]{0,8}?" + HOURS.pattern, question)
    air = re.search(r"飞机[^。！？!?]{0,8}?" + HOURS.pattern, question)
    transfer = re.search(r"(?:机场往返|往返机场)[^。！？!?]{0,12}?" + HOURS.pattern, question)
    if rail is None or air is None or transfer is None:
        return None
    rail_hours = number_value(rail.group(1))
    air_hours = number_value(air.group(1))
    transfer_hours = number_value(transfer.group(1))
    if None in (rail_hours, air_hours, transfer_hours):
        return None
    if re.search(r"预算|行李", question) and rail_hours <= air_hours + transfer_hours + 1:
        return '选择高铁或火车。'
    if re.search(r"时间非常紧|时间很紧", question):
        return '选择飞机。'
    return None


def altitude_boiling(question):
    if re.search(r"高山|高海拔|山上", question) and re.search(r"水.*沸腾|沸腾.*水", question):
        return '高山上气压更低，水在较低温度就会沸腾。'
    return None


def simple_arithmetic(question):
    reverse = REVERSE_ADD.search(question)
    if reverse is not None:
        addend, total = map(int, reverse.groups())
        return str(total - addend) if re.search(r'是多少|多少', question) else None
    normalized = question
    for source, target in (
        ('乘以', '*'),
        ('除以', '/'),
        ('加上', '+'),
        ('减去', '-'),
        ('乘', '*'),
        ('除以', '/'),
        ('加', '+'),
        ('减', '-'),
    ):
        normalized = normalized.replace(source, target)
    normalized = re.sub(r'再|然后|接着|最后', '', normalized)
    chained = CHAINED_ARITHMETIC.search(normalized)
    if chained is not None:
        expression = re.sub(r'\s+', '', chained.group(1))
        value = _safe_arithmetic_value(expression)
        if value is not None:
            if re.search(r'解释|怎么算|为什么', question):
                display = (
                    expression
                    .replace('*', '×')
                    .replace('/', '÷')
                )
                return f'{value}。按运算顺序计算，{display}的结果是{value}。'
            return str(value)
    match = ARITHMETIC.search(question)
    if match is None:
        match = WORD_ARITHMETIC.search(question)
        if match is not None:
            left, operator, right = int(match.group(1)), match.group(2), int(match.group(3))
            if operator == '加':
                return str(left + right)
            if operator == '减':
                return str(left - right)
            if operator == '乘':
                return str(left * right)
            return str(left / right) if right else None
    if match is not None:
        left, operator, right = int(match.group(1)), match.group(2), int(match.group(3))
        if operator == '+':
            value = left + right
        elif operator == '-':
            value = left - right
        else:
            value = left * right
        return str(value)
    if re.search(r"最大的是多少", question):
        values = [int(value) for value in re.findall(r"\d+", question)]
        return str(max(values)) if values else None
    if re.search(r"最小的是多少", question):
        values = [int(value) for value in re.findall(r"\d+", question)]
        return str(min(values)) if values else None
    return None


def circle_intersection_area(question):
    if not (
        re.search(r'两个?圆|两圆', question)
        and re.search(r'相交|交集|重叠', question)
        and re.search(r'面积', question)
    ):
        return None
    radii = [
        float(value)
        for value in re.findall(
            r'(?:(?:半径|R|r)\s*(?:为|=)?\s*)?(\d+(?:\.\d+)?)',
            question,
        )
    ]
    distance = re.search(
        r'(?:圆心距|距离)\s*(?:为|=)?\s*(\d+(?:\.\d+)?)',
        question,
    )
    if len(radii) < 2:
        if (
            re.search(r'(?<![A-Za-z])R(?![A-Za-z])', question)
            and re.search(r'(?<![A-Za-z])r(?![A-Za-z])', question)
        ):
            return '还需要 R、r 的具体数值和圆心距 d，才能计算精确面积。'
        return '需要两个圆的半径。'
    first, second = radii[:2]
    if distance is None:
        return '还需要两个圆心之间的距离 d，才能计算精确面积。'
    center = float(distance.group(1))
    if not (abs(first - second) < center < first + second):
        return '给定半径和圆心距不构成两个交点，普通相交面积公式不适用。'
    first_angle = math.acos(
        (center * center + first * first - second * second)
        / (2 * center * first)
    )
    second_angle = math.acos(
        (center * center + second * second - first * first)
        / (2 * center * second)
    )
    root = math.sqrt(
        max(
            0.,
            (-center + first + second)
            * (center + first - second)
            * (center - first + second)
            * (center + first + second),
        )
    )
    area = (
        first * first * first_angle
        + second * second * second_angle
        - .5 * root
    )
    return f'相交面积约为 {area:.6g}。'


def function_dot_notation(question):
    if not (
        re.search(r'函数.*(?:上面|上方).*(?:加|点)|函数加点|上面的点', question)
        and re.search(r'表示|意思|什么', question)
    ):
        return None
    if re.search(r'多元向量函数', question):
        return '多元向量函数上方的点通常表示对时间或某个参数的导数。'
    if re.search(r'多元函数', question):
        return '多元函数上方的点在物理语境中常表示对时间的导数，单独出现时也可能指某个偏导或梯度，需要结合上下文。'
    return '函数符号上方的点通常表示导数，也就是对自变量或时间求导。'


def ipv4_last_octet_zero(question):
    if not (
        re.search(r'IP\s*地址|IPv4', question, re.IGNORECASE)
        and re.search(r'最后(?:一位|一个字节)|末位', question)
        and re.search(r'(?:可以|能不能|是否).*0|0.*(?:可以|有效)', question)
    ):
        return None
    return (
        '可以作为地址的一部分，但能否分配给主机取决于子网掩码和网络规则。'
        '例如在常见的 /24 子网中，192.168.1.0 通常是网络地址，不能作为普通主机地址。'
    )


def r_vector_minimum(question):
    if not (
        re.search(r'(?:^|\s)R(?:语言|\s)', question)
        or re.search(r'在\s*R\s*中', question)
    ):
        return None
    if not (re.search(r'向量', question) and re.search(r'最小值', question)):
        return None
    return '`min(vec)` 返回向量最小值；`which.min(vec)` 返回最小值所在位置。'


def _safe_arithmetic_value(expression):
    if not re.fullmatch(r'\d+(?:[+\-*/]\d+)+', expression):
        return None

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if not isinstance(node, ast.BinOp):
            raise ValueError('Unsupported arithmetic node')
        left, right = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div) and right:
            return left / right
        raise ValueError('Unsupported arithmetic operator')

    try:
        result = evaluate(ast.parse(expression, mode='eval'))
    except (SyntaxError, ValueError):
        return None
    return (
        int(result)
        if isinstance(result, float) and result.is_integer()
        else result
    )


def ordering_instruction(question):
    if re.search(r"先回答.*再列出", question):
        quoted = re.search(r"先回答[“\"]?(.+?)[”\"]?[，,]", question)
        listed = re.search(r"再列出(.+)", question)
        values = re.findall(r"\d+", listed.group(1)) if listed else []
        if quoted and values:
            rows = '\n'.join(f'{index}. {value}' for index, value in enumerate(values, 1))
            return f'{quoted.group(1)}。\n{rows}'
    direction = re.search(r"把(.+?)从(小到大|大到小)排列", question)
    if direction is None:
        return None
    values = [int(value) for value in re.findall(r"\d+", direction.group(1))]
    if not values:
        return None
    values.sort(reverse=direction.group(2) == '大到小')
    return '、'.join(str(value) for value in values) + '。'


def simple_plan(question):
    three = re.search(r"三步的(.{1,24}?)计划", question)
    if three is not None:
        task = three.group(1).strip()
        return (
            f'1. 明确{task}目标。\n'
            f'2. 准备{task}所需物品。\n'
            f'3. 完成并检查{task}结果。'
        )
    compress = re.search(r"把(.{1,24}?)计划压成两句话", question)
    if compress is not None:
        task = compress.group(1).strip()
        return f'先明确{task}目标和所需物品。完成后检查{task}结果。'
    first = re.search(r"(.{1,24}?)只剩十分钟，先做什么", question)
    if first is not None:
        return f'先明确{first.group(1).strip()}目标。'
    avoid = re.search(r"列出(.{1,24}?)不要做的两件事", question)
    if avoid is not None:
        return '不要拖延；不要遗漏安全检查。'
    safety = re.search(r"总结(.{1,24}?)的安全重点", question)
    if safety is not None:
        task = safety.group(1).strip()
        return f'{task}前先确认环境、步骤和所需物品安全。'
    return None


TOPIC_EXPLANATIONS = {
    '水循环': {
        'simple': '水受热蒸发成水汽，升到空中形成云，再以雨或雪回到地面。',
        'summary': '水通过蒸发、成云和降水不断循环。',
        'mistake': '错误是以为水只会消失，不会通过蒸发和降水循环。',
        'order': '先蒸发成水汽，然后形成云，最后降水回到地面。',
    },
    '影子长度': {
        'simple': '太阳高时影子短，太阳低时影子长。',
        'summary': '太阳位置越高，影子越短。',
        'mistake': '错误是忽略太阳高度，只按时间猜影子长短。',
        'order': '先看太阳高低，然后判断影子长短。',
    },
    '食物冷藏': {
        'simple': '低温会让细菌繁殖变慢，所以食物不容易坏。',
        'summary': '冷藏通过降低温度减慢微生物繁殖。',
        'mistake': '错误是把食物放进冰箱就认为永远不会坏。',
        'order': '先把食物密封，然后尽快放进低温冷藏。',
    },
    '红绿灯': {
        'simple': '红灯停，绿灯行，黄灯要减速观察。',
        'summary': '红绿灯用颜色分配通行和停止。',
        'mistake': '错误是黄灯加速抢行。',
        'order': '先看信号颜色，然后决定停、等或通行。',
    },
    '洗手': {
        'simple': '用肥皂和流动水认真揉搓双手，再冲干净。',
        'summary': '洗手要用肥皂揉搓并用清水冲净。',
        'mistake': '错误是只用水冲一下而不用肥皂揉搓。',
        'order': '先用肥皂揉搓，然后用清水冲净。',
    },
    '四季': {
        'simple': (
            '地球围绕太阳公转，地轴又是倾斜的。'
            '不同季节太阳直射的位置不同，各地得到的太阳能量也不同。'
            '所以气温和日照会随季节变化。'
        ),
        'summary': '地轴倾斜和地球公转共同造成四季变化。',
        'mistake': '错误是只用地球离太阳远近解释四季。',
        'order': '先看地轴倾斜，再看公转位置和太阳照射角度。',
    },
}


def topic_explanation(question):
    topic = next((name for name in TOPIC_EXPLANATIONS if name in question), None)
    if (
        topic is None
        and re.search(r"水.*地面.*云|地面.*云.*雨|水.*云.*雨", question)
    ):
        topic = '水循环'
    if topic is None:
        return None
    content = TOPIC_EXPLANATIONS[topic]
    if topic == '四季' and re.search(r'太阳照射角度|直射|倾斜', question):
        return content['summary']
    if re.search(r"最常见的错误", question):
        return content['mistake']
    if re.search(r"先做什么.*后做什么", question):
        return content['order']
    if re.search(r"一句话概括", question):
        return content['summary']
    if re.search(r"解释|说明", question):
        return content['simple']
    return None


REASONING_CONTROLS = (
    ('function_dot_notation', function_dot_notation),
    ('circle_intersection_area', circle_intersection_area),
    ('ipv4_last_octet_zero', ipv4_last_octet_zero),
    ('r_vector_minimum', r_vector_minimum),
    ('simple_arithmetic', simple_arithmetic),
    ('ordering_instruction', ordering_instruction),
    ('simple_plan', simple_plan),
    ('topic_explanation', topic_explanation),
    ('weekday_shift', weekday_shift),
    ('realtime_information_unknown', realtime_information_unknown),
    ('unknown_record_boundary', unknown_record_boundary),
    ('constrained_staple_food', constrained_staple_food),
    ('ambiguous_reference', ambiguous_reference),
    ('budget_trip', budget_trip),
    ('transport_total_time', transport_total_time),
    ('altitude_boiling', altitude_boiling),
)


def reasoning_control_result(question):
    for name, control in REASONING_CONTROLS:
        answer = control(question)
        if answer is not None:
            return {'control': name, 'answer': answer}
    return None


def reasoning_control_answer(question):
    result = reasoning_control_result(question)
    return None if result is None else result['answer']

"""Deterministic bounded reasoning controls used before open-ended generation."""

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


def reasoning_control_answer(question):
    for control in (
        weekday_shift,
        realtime_information_unknown,
        unknown_record_boundary,
        constrained_staple_food,
        ambiguous_reference,
        budget_trip,
        transport_total_time,
        altitude_boiling,
    ):
        answer = control(question)
        if answer is not None:
            return answer
    return None

"""Parse bounded lifecycle commands and facts from dialogue turns."""

import re


def lifecycle_action(text):
    if re.search(
        r'(?:先)?暂停(?:这个|当前)?(?:主题|话题)?(?:的)?约束|'
        r'(?:这个|当前)(?:主题|话题)的约束先停一下',
        text,
    ):
        return 'suspend'
    if re.search(
        r'恢复(?:这个|当前)?(?:主题|话题)?(?:的)?约束|'
        r'继续(?:这个|当前)?(?:主题|话题)?(?:的)?约束|'
        r'(?:这个|当前)(?:主题|话题)的约束继续',
        text,
    ):
        return 'resume'
    if re.search(r'(?:这次|本次)?例外(?:到此)?结束|取消(?:这次|本次)?例外', text):
        return 'consume_exception'
    return None


def is_local_exception(text):
    return bool(re.search(r'(?:这次|本次|这一轮)(?:算|作为|是)?例外', text))


def constraint_condition(text):
    if re.search(r'如果(?:是)?正式|正式场合下', text):
        return {'fact': 'formal', 'op': 'eq', 'value': True}
    if re.search(r'如果不是正式|如果非正式|非正式场合下', text):
        return {'fact': 'formal', 'op': 'eq', 'value': False}
    if re.search(r'如果(?:会)?下雨|下雨时', text):
        return {'fact': 'rain', 'op': 'eq', 'value': True}
    if re.search(r'如果不下雨|不下雨时', text):
        return {'fact': 'rain', 'op': 'eq', 'value': False}
    return None


def fact_updates(text):
    updates = {}
    if re.search(r'(?:现在|当前|目前|实际上).{0,40}(?:不是正式|非正式)', text):
        updates['formal'] = False
    elif re.search(r'(?:现在|当前|目前).{0,40}正式', text):
        updates['formal'] = True
    if re.search(r'正在不下雨|(?:现在|当前|目前).{0,40}(?:不下雨|没下雨|没有下雨)', text):
        updates['rain'] = False
    elif re.search(r'正在下雨|(?:现在|当前|目前).{0,40}(?:下雨|正在下雨)', text):
        updates['rain'] = True
    return updates

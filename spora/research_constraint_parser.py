"""Deterministic parser for bounded explicit constraint edits."""

import re

from .research_constraint_state import ConstraintState


NUMBER = {
    '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5,
    '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
}


def number_value(text):
    if text.isdigit():
        return int(text)
    digits = {
        '零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4,
        '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
    }
    units = {'十': 10, '百': 100, '千': 1000}
    total = 0
    current = 0
    for character in text:
        if character in digits:
            current = digits[character]
        elif character in units:
            total += (current or 1) * units[character]
            current = 0
        else:
            return None
    return total + current


def quoted_values(text):
    return re.findall(r'[“"]([^”"]+)[”"]', text)


def looks_like_constraint_edit(text):
    return bool(re.search(
        r'编号|要点|事项|字数|个字|字以内|控制在|标点|禁用词|禁止词|'
        r'必须包含|必须提到|必须出现|一定要有|结尾|最后.*写|'
        r'撤回.*(?:约束|编号|字数|长度|标点|禁用词)|'
        r'(?:取消|撤销|不用|不要).*(?:约束|编号|字数|长度|标点|禁用词)',
        text,
    ))


def apply_constraint_edits(text, state):
    """Apply every explicit bounded edit found in one user turn."""
    changed = False

    revoke_numbered = re.search(
        r'(?:(?:撤回|取消|撤销|不用|不要)(?:刚才的)?编号(?:要求|限制)?|'
        r'(?:编号|条数|条目).{0,4}(?:不用|去掉|不需要|撤销)|'
        r'(?:去掉|取消|撤销|撤回).{0,4}(?:条数|编号|条目)|'
        r'(?:不需要|不用).{0,4}(?:条目|编号))',
        text,
    )
    if revoke_numbered and 'numbered_items' in state.active:
        state.revoke('numbered_items')
        changed = True

    numbered_pair = re.search(
        r'(?:从|由|原来|刚才)?\s*([零〇一二两三四五六七八九十百千\d]+)\s*(?:条|项|点)'
        r'.{0,20}?(?:改为|改成|调整为|缩成|扩成|变成)\s*'
        r'([零〇一二两三四五六七八九十百千\d]+)\s*(?:条|项|点)',
        text,
    )
    number_match = None if numbered_pair else (
        re.search(
            r'(?:用|改为|改成|换成|加入|改用)?\s*'
            r'([零〇一二两三四五六七八九十百千\d])\s*条(?:编号|要点|编号事项)',
            text,
        )
        or re.search(r'编号(?:事项)?改成\s*([零〇一二两三四五六七八九十百千\d])\s*条', text)
        or re.search(r'(?:编号|要点|事项).*?([零〇一二两三四五六七八九十百千\d])\s*条', text)
        or re.search(
            r'(?:分成|三点式|按照|组织成|保留|用|列成)\s*'
            r'([零〇一二两三四五六七八九十百千\d]+)\s*个?\s*(?:条|项|点)',
            text,
        )
        or re.search(
            r'([零〇一二两三四五六七八九十百千\d])\s*(?:条|项|点)式',
            text,
        )
    )
    if numbered_pair or number_match:
        count = number_value(
            numbered_pair.group(2) if numbered_pair else number_match.group(1)
        )
        if count:
            if 'numbered_items' in state.active:
                if state.active['numbered_items'] != count:
                    state.amend('numbered_items', count)
                    changed = True
            else:
                state.add('numbered_items', count)
                changed = True

    if re.search(
        r'(?:(?:撤回|取消|撤销|不用|不要).{0,10}(?:字数|长度)(?:限制|要求)?|'
        r'(?:字数|长度).{0,10}(?:不用限制|撤掉|取消|解除)|'
        r'不限制.{0,8}(?:字数|长度|长短))',
        text,
    ):
        if 'max_chars' in state.active:
            state.revoke('max_chars')
            changed = True
    length_pair = re.search(
        r'(?:字数|长度).{0,20}?(?:从|由)?\s*([零〇一二两三四五六七八九十百千\d]+)'
        r'.{0,20}?(?:降到|放宽到|调整成|改成|收紧到|到|为)\s*'
        r'([零〇一二两三四五六七八九十百千\d]+)',
        text,
    ) or re.search(
        r'([零〇一二两三四五六七八九十百千\d]+)\s*字.{0,20}?'
        r'(?:降到|放宽到|调整成|改成|收紧到|到|为)\s*'
        r'([零〇一二两三四五六七八九十百千\d]+)\s*字',
        text,
    )
    length_match = None if length_pair else (
        re.search(
            r'(?:不要超过|不超过|最多|收紧到|限制到|改成|控制在)\s*'
            r'([零〇一二两三四五六七八九十百千\d]+)\s*(?:个)?字',
            text,
        )
        or re.search(r'([零〇一二两三四五六七八九十百千\d]+)\s*字以内', text)
        or re.search(
            r'(?:字数|长度)(?:最多|上限|压在|控制在|别超过|不超过)?\s*'
            r'([零〇一二两三四五六七八九十百千\d]+)',
            text,
        )
        or re.search(r'别超过\s*([零〇一二两三四五六七八九十百千\d]+)\s*(?:个)?字', text)
    )
    if length_pair or length_match:
        limit = number_value(
            length_pair.group(2) if length_pair else length_match.group(1)
        )
        if limit:
            if 'max_chars' in state.active:
                if state.active['max_chars'] != limit:
                    state.amend('max_chars', limit)
                    changed = True
            else:
                state.add('max_chars', limit)
                changed = True

    if re.search(
        r'(?:(?:撤回|取消|撤销|不用|不再).{0,10}(?:不使用标点(?:符号)?|标点(?:符号)?)(?:的要求|要求)?|'
        r'(?:标点(?:符号)?).{0,10}(?:可以正常|恢复|解除|禁令取消))',
        text,
    ):
        if 'no_punctuation' in state.active:
            state.revoke('no_punctuation')
            changed = True
    elif re.search(
        r'不要使用标点|不使用标点|不要标点|去掉标点|删除标点|'
        r'不能有标点|标点.*省掉|不要写任何标点|不带标点',
        text,
    ):
        if 'no_punctuation' not in state.active:
            state.add('no_punctuation', True)
            changed = True

    forbidden = re.search(
        r'(?:不要使用|不要用|不要出现|禁止出现|不能用|禁用词改成|禁用词是|'
        r'避开|不准使用|不能写|请禁用)\s*[“"]([^”"]+)[”"]',
        text,
    )
    forbidden_pair = re.search(
        r'[“"]([^”"]+)[”"].{0,20}(?:更新为|改成|改禁|更新成|换成).{0,10}'
        r'[“"]([^”"]+)[”"]',
        text,
    )
    if forbidden_pair:
        value = forbidden_pair.group(2)
        if 'forbidden_word' in state.active:
            if state.active['forbidden_word'] != value:
                state.amend('forbidden_word', value)
                changed = True
        else:
            state.add('forbidden_word', value)
            changed = True
        forbidden = None
    if forbidden:
        value = forbidden.group(1)
        if 'forbidden_word' in state.active:
            if state.active['forbidden_word'] != value:
                state.amend('forbidden_word', value)
                changed = True
        else:
            state.add('forbidden_word', value)
            changed = True
    if re.search(
        r'(?:(?:撤回|取消|撤销|不用|不要).{0,10}(?:禁用词|禁止词)(?:要求|限制)?|'
        r'不再禁用|可以用了|撤掉.*禁用词|解除.*禁用词|那个禁用词解除)',
        text,
    ):
        if 'forbidden_word' in state.active:
            state.revoke('forbidden_word')
            changed = True

    if re.search(
        r'必须包含|必须提到|必须出现|一定要有|记得带上|要出现|'
        r'必须写到|不要漏掉',
        text,
    ):
        values = quoted_values(text)
        if values:
            value = values[-1]
            if 'contains_phrase' in state.active:
                if state.active['contains_phrase'] != value:
                    state.amend('contains_phrase', value)
                    changed = True
            else:
                state.add('contains_phrase', value)
                changed = True

    if re.search(
        r'最后(?:再)?写|结尾(?:写|加上)|最后一句写|'
        r'最后收在|末尾放|结尾一句用|最后补上',
        text,
    ):
        values = quoted_values(text)
        if values:
            value = values[-1]
            if 'ends_with' in state.active:
                if state.active['ends_with'] != value:
                    state.amend('ends_with', value)
                    changed = True
            else:
                state.add('ends_with', value)
                changed = True

    return changed


def compile_constraint_state(texts):
    state = ConstraintState()
    for text in texts:
        apply_constraint_edits(text, state)
    return state

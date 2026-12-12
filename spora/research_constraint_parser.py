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
    if text == '八十':
        return 80
    if text == '六十':
        return 60
    if text in NUMBER:
        return NUMBER[text]
    return None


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
        r'(?:撤回|取消|撤销|不用|不要)(?:刚才的)?编号(?:要求|限制)?',
        text,
    )
    if revoke_numbered and 'numbered_items' in state.active:
        state.revoke('numbered_items')
        changed = True

    number_match = (
        re.search(
            r'(?:用|改为|改成|换成|加入|改用)?\s*'
            r'([一二两三四五六七八九十\d])\s*条(?:编号|要点|编号事项)',
            text,
        )
        or re.search(r'编号(?:事项)?改成\s*([一二两三四五六七八九十\d])\s*条', text)
        or re.search(r'(?:编号|要点|事项).*?([一二两三四五六七八九十\d])\s*条', text)
    )
    if number_match:
        count = number_value(number_match.group(1))
        if count:
            if 'numbered_items' in state.active:
                if state.active['numbered_items'] != count:
                    state.amend('numbered_items', count)
                    changed = True
            else:
                state.add('numbered_items', count)
                changed = True

    if re.search(r'(?:撤回|取消|撤销|不用|不要).*(?:字数|长度)(?:限制|要求)?', text):
        if 'max_chars' in state.active:
            state.revoke('max_chars')
            changed = True
    length_match = (
        re.search(
            r'(?:不要超过|不超过|最多|收紧到|限制到|改成|控制在)\s*'
            r'([一二两三四五六七八九十\d]+)\s*(?:个)?字',
            text,
        )
        or re.search(r'([一二两三四五六七八九十\d]+)\s*字以内', text)
    )
    if length_match:
        limit = number_value(length_match.group(1))
        if limit:
            if 'max_chars' in state.active:
                if state.active['max_chars'] != limit:
                    state.amend('max_chars', limit)
                    changed = True
            else:
                state.add('max_chars', limit)
                changed = True

    if re.search(
        r'(?:撤回|取消|撤销|不用|不再).*(?:不使用标点(?:符号)?|标点(?:符号)?)(?:的要求|要求)?',
        text,
    ):
        if 'no_punctuation' in state.active:
            state.revoke('no_punctuation')
            changed = True
    elif re.search(r'不要使用标点|不使用标点|不要标点|去掉标点|删除标点', text):
        if 'no_punctuation' not in state.active:
            state.add('no_punctuation', True)
            changed = True

    forbidden = re.search(
        r'(?:不要使用|不要用|不要出现|禁止出现|不能用|禁用词改成|禁用词是)\s*'
        r'[“"]([^”"]+)[”"]',
        text,
    )
    if forbidden:
        value = forbidden.group(1)
        if 'forbidden_word' in state.active:
            if state.active['forbidden_word'] != value:
                state.amend('forbidden_word', value)
                changed = True
        else:
            state.add('forbidden_word', value)
            changed = True
    if re.search(r'(?:撤回|取消|撤销|不用|不要).*(?:禁用词|禁止词)(?:要求|限制)?', text):
        if 'forbidden_word' in state.active:
            state.revoke('forbidden_word')
            changed = True

    if re.search(r'必须包含|必须提到|必须出现|一定要有', text):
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

    if re.search(r'最后(?:再)?写|结尾(?:写|加上)|最后一句写', text):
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

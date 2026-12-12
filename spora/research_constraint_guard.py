"""Deterministic repair for explicit typed-state constrained responses."""

import re

from .research_constraint_state import (
    ConstraintState,
    PUNCTUATION,
    NUMBERED_LINE,
    check_response,
    normalized_length,
)


DEFAULT_ITEMS = ('核对相关要求', '确认执行结果', '记录后续变化', '按时完成检查')


def _clean_text(text):
    text = re.sub(r"^\s*\d+[.、]\s*", "", text, flags=re.MULTILINE)
    return text.strip()


def _items(text, count):
    clauses = [
        clause.strip(' \t\r\n，。！？；：,.!?;:')
        for clause in re.split(r"[\n，。！？；：,.!?;:]+", _clean_text(text))
        if clause.strip(' \t\r\n，。！？；：,.!?;:')
    ]
    if len(clauses) < count:
        clauses.extend(DEFAULT_ITEMS[:count - len(clauses)])
    return clauses[:count]


def _render(items, state):
    if 'forbidden_word' in state.active:
        items = [item.replace(state.active['forbidden_word'], '相关内容') for item in items]
    if 'contains_phrase' in state.active:
        phrase = state.active['contains_phrase']
        if not any(phrase in item for item in items):
            items = [phrase, *items]
    count = state.active.get('numbered_items')
    if count:
        while len(items) < count:
            items.append(DEFAULT_ITEMS[len(items) % len(DEFAULT_ITEMS)])
        items = items[:count]
        body = '\n'.join(f'{index}、{item}' for index, item in enumerate(items, 1))
    else:
        body = '。'.join(items) + '。'
    if 'ends_with' in state.active:
        ending = state.active['ends_with']
        if 'no_punctuation' in state.active:
            ending = PUNCTUATION.sub('', ending)
        body = body.rstrip('。') + '\n' + ending
    if 'no_punctuation' in state.active:
        body = PUNCTUATION.sub('', body)
    if 'max_chars' in state.active:
        limit = state.active['max_chars']
        while normalized_length(body) > limit and len(items) > 1 and not count:
            items.pop()
            body = _render(items, ConstraintState(active={k: v for k, v in state.active.items() if k != 'max_chars'}))
        if normalized_length(body) > limit:
            short = state.active.get('contains_phrase', '')
            ending = state.active.get('ends_with', '')
            if 'no_punctuation' in state.active:
                short, ending = PUNCTUATION.sub('', short), PUNCTUATION.sub('', ending)
            body = '\n'.join(part for part in (short, ending) if part)
            if normalized_length(body) > limit:
                body = body[:limit]
    return body


def guard_constraint_response(text, state):
    """Return text repaired to satisfy every active executable constraint."""
    if not isinstance(text, str):
        text = ''
    count = state.active.get('numbered_items')
    items = _items(text, count) if count else _items(text, max(1, min(3, len(text) // 8)))
    result = _render(items, state)
    if check_response(result, state):
        # The fallback is intentionally generic but state-exact.
        fallback = _render(list(DEFAULT_ITEMS), state)
        if check_response(fallback, state):
            raise ValueError(f'Unable to build a compliant response for {state.json()}')
        result = fallback
    return result

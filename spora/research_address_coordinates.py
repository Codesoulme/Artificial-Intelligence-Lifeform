"""Compare explicit address suffixes without rewriting an observation or its place name."""

import re


_TOKEN = re.compile(r'([0-9０-９零〇一二两三四五六七八九十百千万]+)(号楼|单元|号|栋|幢|组|楼|层|室)')
_LEVEL = {'组': 0, '号': 1, '号楼': 2, '栋': 2, '幢': 2, '单元': 3, '楼': 4, '层': 4, '室': 5}
_WIDTH = str.maketrans('０１２３４５６７８９', '0123456789')


def _ordinal(raw):
    from cn2an import an2cn, cn2an

    text = raw.translate(_WIDTH)
    if len(text) > 12:
        return None
    if text.isascii() and text.isdecimal():
        return None if text.startswith('0') else int(text)
    # A room code read digit by digit is not necessarily a cardinal number.
    if not re.fullmatch('[零一二三四五六七八九十百千万]+', text):
        return None
    try:
        value = cn2an(text, 'strict')
        return value if value > 0 and an2cn(value) == text else None
    except ValueError:
        return None


def _suffix(text):
    start = end = len(text)
    parts = []
    for match in _TOKEN.finditer(text):
        if match.start() != end:
            start = match.start()
            parts.clear()
        parts.append(match.groups())
        end = match.end()
    return (text[:start], parts) if end == len(text) else (text, [])


def coordinate_signal(field, before, after):
    """None delegates to the semantic probe; 'uncertain' explicitly defers admission."""
    if field != 'residence':
        return None
    if before == after:
        return 'alias'
    left, first = _suffix(before)
    right, second = _suffix(after)
    if not first and not second:
        return None
    if left != right:
        return None
    if not left or not first or not second:
        return 'uncertain'
    for parts in (first, second):
        levels = [_LEVEL[unit] for _, unit in parts]
        if levels != sorted(set(levels)):
            return 'uncertain'
    for (a, u), (b, v) in zip(first, second):
        if u != v:
            return 'uncertain'
        if a == b:
            continue
        x, y = _ordinal(a), _ordinal(b)
        if x is None or y is None:
            return 'uncertain'
        if x != y:
            return 'change'
    return 'alias' if len(first) == len(second) else 'uncertain'

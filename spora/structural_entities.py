"""Finite structural entity surfaces used by the research bridge."""


NAMES = (
    '小林',
    '阿宁',
    '小雨',
    '阿哲',
    '小梅',
    '阿远',
    '小岚',
    '阿明',
)
KEYS = (6, 22, 35, 51, 16, 27, 42, 10)
UNKNOWN = ('阿松', '小雪', '阿禾', '小青', '阿星', '小北')
ALIASES = {
    '小林': ('Xiaolin', 'Xiao Lin', '小林同学'),
    '阿宁': ('Aning', 'A Ning', '小宁'),
    '小雨': ('Xiaoyu', 'Xiao Yu', '雨雨'),
    '阿哲': ('Azhe', 'A Zhe', '哲哥'),
    '小梅': ('Xiaomei', 'Xiao Mei', '梅梅'),
    '阿远': ('Ayuan', 'A Yuan', '远远'),
    '小岚': ('Xiaolan', 'Xiao Lan', '岚岚'),
    '阿明': ('Aming', 'A Ming', '明明'),
}

ENTITY_SURFACES = tuple(
    surface
    for name in NAMES
    for surface in (name, *ALIASES[name])
)
ALIAS_PAIRS = tuple(
    (alias, key)
    for name, key in zip(NAMES, KEYS, strict=True)
    for alias in ALIASES[name]
)

_RELATIONAL_PREFIXES = (
    '的朋友',
    '的同学',
    '的同事',
    '的家人',
    '的妈妈',
    '的爸爸',
    '的哥哥',
    '的姐姐',
    '的弟弟',
    '的妹妹',
    '的老师',
    '的老板',
    "'s friend",
    "'s colleague",
    "'s classmate",
    "'s mother",
    "'s father",
    "'s brother",
    "'s sister",
    '’s friend',
    '’s colleague',
    '’s classmate',
    '’s mother',
    '’s father',
    '’s brother',
    '’s sister',
)


def _valid_ascii_boundary(question, start, end):
    if not any(
        character.isascii() and character.isalnum()
        for character in question[start:end]
    ):
        return True
    before = question[start - 1] if start else ''
    after = question[end] if end < len(question) else ''
    return not (
        (before and before.isascii() and before.isalnum())
        or (after and after.isascii() and after.isalnum())
    )


def known_entity_in_question(question, surfaces):
    if not isinstance(question, str) or not question.strip():
        return False
    for surface in sorted(set(surfaces), key=len, reverse=True):
        if not isinstance(surface, str) or not surface:
            raise ValueError('Known entity surfaces must be nonempty strings')
        start = question.find(surface)
        while start >= 0:
            end = start + len(surface)
            tail = question[end:]
            if (
                _valid_ascii_boundary(question, start, end)
                and not tail.startswith(_RELATIONAL_PREFIXES)
            ):
                return True
            start = question.find(surface, start + 1)
    return False

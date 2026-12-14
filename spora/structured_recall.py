"""Deterministic lexical recall for explicitly stored structured text."""

import re

from .structural_entities import ALIASES, known_entity_in_question


_CJK = re.compile(r'[\u3400-\u9fff]')
_GENERIC_CHARS = set('喜欢什么的了呢吗呀吧是在有和与')
_RELATION_RULES = {
    'drink_preference': {
        'fact': (
            ('喜欢', '喜爱', '爱', '偏爱', '常喝', '最常'),
            ('喝', '饮品', '饮料'),
        ),
        'query': (
            ('喜欢', '喜爱', '爱', '偏爱', '常', '平时', '最'),
            ('喝', '饮品', '饮料'),
        ),
    },
    'residence': {
        'fact': (('住', '居住', '生活在', '地址', '家'),),
        'query': (('住', '居住', '生活在', '地址', '家'),),
    },
    'occupation': {
        'fact': (('工作', '职业', '上班', '做什么'),),
        'query': (('工作', '职业', '上班', '做什么'),),
    },
    'age': {
        'fact': (('年龄', '岁', '多大'),),
        'query': (('年龄', '岁', '多大'),),
    },
}


def identity_matches(question, identity_text):
    if not isinstance(question, str) or not isinstance(identity_text, str):
        return False
    identity_text = identity_text.strip()
    if not identity_text:
        return False
    surfaces = (identity_text, *ALIASES.get(identity_text, ()))
    return known_entity_in_question(question, surfaces)


def relation_match(question, fact_text):
    for name, rule in _RELATION_RULES.items():
        if all(
            any(term in fact_text for term in group)
            for group in rule['fact']
        ) and all(
            any(term in question for term in group)
            for group in rule['query']
        ):
            return name
    return None


def relation_label_match(question, relation_label):
    rule = _RELATION_RULES.get(relation_label)
    return bool(
        rule is not None
        and all(
            any(term in question for term in group)
            for group in rule['query']
        )
    )


def fact_relevance(question, identity_text, fact_text, relation_label=None):
    if (
        not identity_matches(question, identity_text)
        or not isinstance(fact_text, str)
        or not fact_text.strip()
    ):
        return {'matched': False, 'overlap': 0, 'threshold': 2}
    relation = (
        relation_label
        if relation_label_match(question, relation_label)
        else relation_match(question, fact_text)
    )
    identity_chars = set(_CJK.findall(identity_text))
    query_chars = (
        set(_CJK.findall(question))
        - identity_chars
        - _GENERIC_CHARS
    )
    fact_chars = set(_CJK.findall(fact_text)) - _GENERIC_CHARS
    overlap = len(query_chars & fact_chars)
    threshold = 1 if len(fact_chars) <= 2 else 2
    return {
        'matched': relation is not None or overlap >= threshold,
        'overlap': overlap,
        'threshold': threshold,
        'relation': relation,
    }

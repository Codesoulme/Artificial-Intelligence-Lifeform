"""Explicit short-fact writes and recall over persisted structured memory."""

from difflib import SequenceMatcher
import re


REMEMBER = re.compile(
    r"^(?:/记住|请记住|记住|帮我记住)[：:，,\s]*(?P<fact>.+?)\s*[。！!]?$"
)


def remember_fact(question):
    if not isinstance(question, str):
        return None
    match = REMEMBER.fullmatch(question.strip())
    if match is None:
        return None
    fact = match.group('fact').strip()
    return fact or None


def fact_relation(fact):
    fact = ' '.join(str(fact).split())
    if not fact:
        raise ValueError('Fact must be nonempty')
    return 'fact:' + fact


def compact_fact(fact):
    """Split a short first-person fact into compact identity and value lanes."""
    fact = ' '.join(str(fact).split()).strip('。！!')
    if not fact:
        raise ValueError('Fact must be nonempty')
    patterns = (
        (
            re.compile(r'^我对(?P<value>.+?)不过敏$'),
            lambda _match: '我:过敏',
            lambda match: match.group('value').strip() + '不过敏',
        ),
        (
            re.compile(r'^我对(?P<value>.+?)过敏$'),
            lambda _match: '我:过敏',
            lambda match: match.group('value').strip(),
        ),
        (
            re.compile(r'^我住在(?P<value>.+)$'),
            lambda _match: '我:住址',
            lambda match: match.group('value').strip(),
        ),
        (
            re.compile(r'^我的(?P<attribute>.+?)是(?P<value>.+)$'),
            lambda match: '我:' + match.group('attribute').strip(),
            lambda match: match.group('value').strip(),
        ),
        (
            re.compile(r'^我喜欢(?P<attribute>喝|吃|看|读|玩)(?P<value>.+)$'),
            lambda match: '我:喜欢' + match.group('attribute').strip(),
            lambda match: match.group('value').strip(),
        ),
        (
            re.compile(r'^我不吃(?P<value>.+)$'),
            lambda _match: '我:饮食禁忌',
            lambda match: match.group('value').strip(),
        ),
        (
            re.compile(r'^我不能吃(?P<value>.+)$'),
            lambda _match: '我:饮食禁忌',
            lambda match: match.group('value').strip(),
        ),
    )
    for pattern, identity, value in patterns:
        match = pattern.fullmatch(fact)
        if match is None:
            continue
        value_text = value(match)
        if not value_text:
            break
        return {
            'fact': fact,
            'memory_key': identity(match),
            'value_text': value_text,
        }
    return {
        'fact': fact,
        'memory_key': '事实:' + fact[:120],
        'value_text': fact,
    }


def render_fact_answer(memory_key, value):
    if not isinstance(memory_key, str) or not isinstance(value, str):
        raise ValueError('Stored fact key and value must be text')
    value = value.strip()
    if memory_key == '我:过敏':
        return (
            f'你对{value[:-3]}不过敏。'
            if value.endswith('不过敏')
            else f'你对{value}过敏。'
        )
    if memory_key == '我:住址':
        return f'你住在{value}。'
    if memory_key.startswith('我:喜欢'):
        return f'你{memory_key[2:]}{value}。'
    if memory_key == '我:饮食禁忌':
        return f'你不吃{value}。'
    if memory_key.startswith('我:') and memory_key[2:]:
        return f'你的{memory_key[2:]}是{value}。'
    return value.rstrip('。！!') + '。'


def _char_bigrams(text):
    compact = ''.join(
        character
        for character in str(text)
        if character.strip()
    )
    if len(compact) < 2:
        return {compact} if compact else set()
    return {compact[index:index + 2] for index in range(len(compact) - 1)}


def fact_match_score(question, fact):
    query = _char_bigrams(question)
    candidate = _char_bigrams(fact)
    if not query or not candidate:
        return 0.
    overlap = len(query & candidate) / len(query | candidate)
    sequence = SequenceMatcher(None, question, fact, autojunk=False).ratio()
    return .7 * overlap + .3 * sequence


def best_stored_fact(question, relations, *, threshold=.12):
    if not isinstance(question, str) or not question.strip():
        return None
    if not isinstance(relations, dict):
        raise ValueError('Structured relations must be a mapping')
    candidates = []
    for (entity, relation), slot in relations.items():
        if entity != 0 or not isinstance(relation, str) or not relation.startswith('fact:'):
            continue
        fact = relation[len('fact:'):]
        candidate = ' '.join((
            fact.replace(':', ' '),
        ))
        score = fact_match_score(question, candidate)
        candidates.append((score, slot, fact))
    if not candidates:
        return None
    score, slot, key = max(candidates)
    if score < threshold:
        return None
    return {'score': score, 'slot': slot, 'memory_key': key}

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
            re.compile(r'^我对(?P<value>.+?)过敏$'),
            lambda _match: '我过敏',
        ),
        (
            re.compile(r'^我住在(?P<value>.+)$'),
            lambda _match: '我住址',
        ),
        (
            re.compile(r'^我的(?P<attribute>.+?)是(?P<value>.+)$'),
            lambda match: '我' + match.group('attribute').strip(),
        ),
        (
            re.compile(r'^我喜欢(?P<attribute>喝|吃|看|读|玩)(?P<value>.+)$'),
            lambda match: '我喜欢' + match.group('attribute').strip(),
        ),
        (
            re.compile(r'^我不吃(?P<value>.+)$'),
            lambda _match: '我饮食禁忌',
        ),
        (
            re.compile(r'^我不能吃(?P<value>.+)$'),
            lambda _match: '我饮食禁忌',
        ),
    )
    for pattern, identity in patterns:
        match = pattern.fullmatch(fact)
        if match is None:
            continue
        identity_text = identity(match)
        value = match.group('value').strip()
        if not value:
            break
        return {
            'fact': fact,
            'identity_text': identity_text,
            'value_text': value,
        }
    return {
        'fact': fact,
        'identity_text': '个人事实',
        'value_text': fact,
    }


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
        compact = compact_fact(fact)
        candidate = ' '.join((
            compact['identity_text'],
            compact['value_text'],
        ))
        score = fact_match_score(question, candidate)
        candidates.append((score, slot, fact))
    if not candidates:
        return None
    score, slot, fact = max(candidates)
    if score < threshold:
        return None
    return {'score': score, 'slot': slot, 'fact': fact}

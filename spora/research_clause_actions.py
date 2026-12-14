"""Bind a frozen model's clause decisions to visible entities and original spans."""

import re
from unicodedata import normalize

from spora.research_clause_intent import clause_ends


def clauses(text):
    if not text.strip():
        return []
    parts, start = [], 0
    for end in clause_ends(text):
        if end + 1 != len(text):
            if text[end] not in '。！？；.!?;\n':
                continue
            if text[end] == '.' and end and all(c.isascii() and c.isalnum() for c in (text[end-1], text[end+1])):
                continue
        raw = text[start:end + 1]
        if raw.strip():
            left = start + len(raw) - len(raw.lstrip())
            right = start + len(raw.rstrip())
            parts.append((left, right, text[left:right]))
        start = end + 1
    return parts


def compact_name(text):
    return ''.join(normalize('NFKC', text).split()).casefold()


def named_sources(text, candidates):
    searchable = compact_name(text)
    return {source for source, name in candidates if compact_name(name) and compact_name(name) in searchable}


def substitute_names(text, replacements):
    """Replace recorded exact surface forms simultaneously in the action view."""
    active = {name: value for name, value in replacements.items() if name and name in text}
    if not active:
        return text
    ordered = sorted(active, key=len, reverse=True)
    pattern = re.compile('|'.join(map(re.escape, ordered)))
    return pattern.sub(lambda match: active[match.group()], text)


def bind_clauses(text, parts, actions, candidates):
    result, prior = [], None
    for (left, right, clause), action in zip(parts, actions, strict=True):
        if text[left:right] != clause:
            raise ValueError('Clause does not match its source span')
        matches = named_sources(clause, candidates)
        only = next(iter(matches)) if len(matches) == 1 else None
        target = only
        if action == 'ask' and not matches and re.search(r'这(?:家|个|间|处)|它家|那里|那家', clause):
            target = prior
        if action == 'uncommitted':
            target = None
        if matches:
            prior = only
        result.append(dict(action=action, source=target, start=left, end=right))
    return result

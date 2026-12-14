"""Parse explicit candidate choices without interpreting ordinary numbers."""

import re


_NUMBERS = {
    '一': 1,
    '二': 2,
    '三': 3,
    '四': 4,
    '五': 5,
    '六': 6,
    '七': 7,
    '八': 8,
}
_SELECTION = re.compile(
    r'(?:选|要|用|保留)?\s*第\s*([1-8一二三四五六七八])\s*(?:个|条|项|号)?'
)
_DIRECT = re.compile(
    r'(?:我)?\s*(?:选|要|用|保留)\s*([1-8])\s*(?:个|条|项|号)'
)
_COMMAND = re.compile(
    r'^/choose\s+([1-8])(?:\s+(.+))?$',
    re.IGNORECASE,
)


def _number(text):
    return int(text) if text.isdigit() else _NUMBERS[text]


def parse_candidate_selection(text, candidate_count=None):
    if not isinstance(text, str) or not text.strip():
        return None
    if (
        candidate_count is not None
        and (type(candidate_count) is not int or candidate_count < 1)
    ):
        raise ValueError('Candidate count must be positive')
    match = (
        _COMMAND.search(text.strip())
        or _SELECTION.search(text)
        or _DIRECT.search(text)
    )
    if match is None:
        return None
    index = _number(match.group(1)) - 1
    if candidate_count is not None and index >= candidate_count:
        return None
    return index


def parse_candidate_command(text, candidate_count=None):
    if not isinstance(text, str):
        return None
    match = _COMMAND.match(text.strip())
    if match is None:
        return None
    if (
        candidate_count is not None
        and (type(candidate_count) is not int or candidate_count < 1)
    ):
        raise ValueError('Candidate count must be positive')
    index = _number(match.group(1)) - 1
    if candidate_count is not None and index >= candidate_count:
        return None
    rationale = (match.group(2) or '').strip() or None
    return {
        'index': index,
        'rationale': rationale,
    }

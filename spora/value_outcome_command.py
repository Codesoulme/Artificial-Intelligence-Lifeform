"""Parse explicit outcome commands entered during chat."""

import math
import re


OUTCOMES = {'success', 'failure', 'mixed', 'unknown'}
_COMMAND = re.compile(
    r'^/outcome\s+'
    r'(success|failure|mixed|unknown)'
    r'(?:\s+(user|tool|runtime))?'
    r'(?:\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)))?'
    r'(?:\s+(.+))?$',
    re.IGNORECASE,
)


def parse_outcome_command(text):
    if not isinstance(text, str):
        return None
    match = _COMMAND.match(text.strip())
    if match is None:
        return None
    score = float(match.group(3)) if match.group(3) is not None else None
    if score is not None and (not math.isfinite(score) or not -1 <= score <= 1):
        raise ValueError('Outcome score must be in [-1, 1]')
    return {
        'outcome': match.group(1).lower(),
        'source': (match.group(2) or 'user').lower(),
        'score': score,
        'text': (match.group(4) or '').strip() or None,
    }

"""Typed, executable dialogue constraints with revoked-value tombstones."""

from dataclasses import dataclass, field
import json
import re


FAMILIES = (
    'contains_phrase',
    'ends_with',
    'forbidden_word',
    'max_chars',
    'no_punctuation',
    'numbered_items',
)
PUNCTUATION = re.compile(r"[，。！？；：,.!?;:]")
NUMBERED_LINE = re.compile(r"^\s*(\d+)[.、]\s*(.+)$")


def normalized_length(text):
    return len(re.sub(r"\s+", "", text))


@dataclass
class ConstraintState:
    active: dict[str, object] = field(default_factory=dict)
    revoked: dict[str, list[object]] = field(default_factory=dict)

    def add(self, family, value):
        self._validate(family, value)
        if family in self.active:
            raise ValueError(f'Constraint {family} is already active; amend it instead')
        self.active[family] = value

    def amend(self, family, value):
        self._validate(family, value)
        if family not in self.active:
            raise ValueError(f'Cannot amend inactive constraint {family}')
        old = self.active[family]
        if old == value:
            raise ValueError('Amendment does not change the active constraint')
        self.revoked.setdefault(family, []).append(old)
        self.active[family] = value

    def revoke(self, family):
        if family not in self.active:
            raise ValueError(f'Cannot revoke inactive constraint {family}')
        self.revoked.setdefault(family, []).append(self.active.pop(family))

    def _validate(self, family, value):
        if family not in FAMILIES:
            raise ValueError(f'Unknown constraint family {family}')
        if family in ('contains_phrase', 'ends_with', 'forbidden_word'):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{family} requires nonempty text')
        elif family in ('max_chars', 'numbered_items'):
            if type(value) is not int or value < 1:
                raise ValueError(f'{family} requires a positive integer')
        elif family == 'no_punctuation' and value is not True:
            raise ValueError('no_punctuation is a boolean constraint')

    def copy(self):
        return ConstraintState(
            active=dict(self.active),
            revoked={family: list(values) for family, values in self.revoked.items()},
        )

    def canonical(self):
        return {
            'active': [
                {'family': family, 'value': self.active[family]}
                for family in sorted(self.active)
            ],
            'revoked': [
                {'family': family, 'value': value}
                for family in sorted(self.revoked)
                for value in self.revoked[family]
            ],
        }

    def json(self):
        return json.dumps(self.canonical(), ensure_ascii=False, sort_keys=True)


def check_response(text, state):
    """Return deterministic violations of every active constraint."""
    violations = []
    if not isinstance(text, str) or not text.strip():
        return ['empty_response']
    if 'max_chars' in state.active and normalized_length(text) > state.active['max_chars']:
        violations.append('max_chars')
    if 'numbered_items' in state.active:
        count = state.active['numbered_items']
        numbered = []
        for line in text.splitlines():
            match = NUMBERED_LINE.match(line)
            if match:
                numbered.append(int(match.group(1)))
        if numbered != list(range(1, count + 1)):
            violations.append('numbered_items')
    if 'ends_with' in state.active and not text.rstrip().endswith(state.active['ends_with']):
        violations.append('ends_with')
    if ('forbidden_word' in state.active
            and state.active['forbidden_word'] in text):
        violations.append('forbidden_word')
    if ('contains_phrase' in state.active
            and state.active['contains_phrase'] not in text):
        violations.append('contains_phrase')
    if 'no_punctuation' in state.active and PUNCTUATION.search(text):
        violations.append('no_punctuation')
    return violations

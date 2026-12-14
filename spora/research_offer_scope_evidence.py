"""Inspect observable scope and non-approval cues before applying a pending write."""

from dataclasses import dataclass
import re


_QUOTE_PAIRS = {'「': '」', '『': '』', '“': '”', '‘': '’', '"': '"'}
_CLAUSE = re.compile(r'[^，,。；;！？!?\n]+[，,。；;！？!?\n]?')
_READ_ONLY = re.compile(r'(?:只|仅)(?:想|是|需要)?(?:核对|查阅|查询|查一下|问一下|确认一下现状)|不(?:要|用|必|需)修改')
_PUNCTUATION = ' ，,。；;！？!?\n\t'


@dataclass(frozen=True)
class ConfirmationEvidence:
    bound: bool
    read_only: bool
    span: tuple[int, int] | None


def _without_reported_speech(text, literals):
    visible = list(text)
    stack = []
    for position, character in enumerate(text):
        if stack and character == stack[-1][1]:
            begin, _ = stack.pop()
            if not stack:
                if text[begin + 1:position].strip() in literals:
                    visible[begin] = visible[position] = ' '
                else:
                    visible[begin:position + 1] = ' ' * (position - begin + 1)
        elif character in _QUOTE_PAIRS:
            stack.append((position, _QUOTE_PAIRS[character]))
    if stack:
        begin = stack[0][0]
        visible[begin:] = ' ' * (len(text) - begin)
    return ''.join(visible)


def _read_only_clause(text):
    return '?' in text or '？' in text or bool(_READ_ONLY.search(text))


def inspect_confirmation(text, owners, target, pending_value, literals=()):
    """Find the evidence for one already proposed action, without authorizing it.

    A single unquoted, named owner can address its open proposal. When several
    owners are named, one clause must name the target and its live value
    together. Replies without names still go through the presentation binding.
    """
    if target not in owners:
        raise ValueError('The pending write must refer to a registered owner')
    visible = _without_reported_speech(text, {*owners, *literals})
    all_named = tuple(owner for owner in owners if owner in visible)
    clauses = list(_CLAUSE.finditer(visible))
    if not all_named:
        quoted_address = any(owner in text for owner in owners)
        return ConfirmationEvidence(not quoted_address, _read_only_clause(visible), None)
    if target not in all_named:
        return ConfirmationEvidence(False, False, None)
    own = [part for part in clauses if target in part.group() and
           not any(owner != target and owner in part.group() for owner in all_named)]
    if len(all_named) > 1:
        own = [part for part in own if pending_value and pending_value in part.group()]
    if not own:
        return ConfirmationEvidence(len(all_named) == 1, _read_only_clause(visible), None)
    standalone = len(all_named) == 1 and any(
        _READ_ONLY.fullmatch(part.group().strip(_PUNCTUATION)) for part in clauses
    )
    affirmative_context = next((part for part in own if not _read_only_clause(part.group())), None)
    selected = affirmative_context or own[0]
    return ConfirmationEvidence(True, standalone or affirmative_context is None, selected.span())


def source_read_only(text):
    """Identify overt checking or question form, ignoring reported speech."""
    return _read_only_clause(_without_reported_speech(text, ()))

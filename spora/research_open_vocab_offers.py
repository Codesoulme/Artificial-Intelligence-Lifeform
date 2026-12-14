"""Bind a session-local pending value to a versioned open-vocabulary address."""

from dataclasses import dataclass

from .durable import RevisionConflict
from .research_open_vocab_dialogue import read_tokens
from .research_pending_offers import Proposal, ProposalQueue


@dataclass(frozen=True)
class PendingValue:
    name: str
    field: str
    options: tuple[tuple[int, ...], ...]
    event: int | None
    previous: tuple[int, ...] | None


@dataclass(frozen=True)
class ActiveOption:
    proposal: Proposal
    option: int
    name: str
    field: str
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class PresentedOption:
    candidate: ActiveOption
    turn: int


class OpenVocabularyOffers(ProposalQueue):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self._presented = None

    def _refresh(self):
        try:
            self.store.assert_current()
        except RevisionConflict:
            self.store.reload()

    def _key(self, name, field):
        return next((entry['key'] for entry in self.store.registry
                     if entry['name'] == name and entry['field'] == field), None)

    def _record(self, key):
        owners = self.store.state.owners
        event = next((i for i in range(len(owners) - 1, -1, -1) if owners[i] == key), None)
        return event, read_tokens(self.store.state, self.store.vocab, key, None)

    def propose(self, name, field, tokens, *, turn, valid_through):
        return self.propose_options(name, field, (tokens,), turn=turn, valid_through=valid_through)

    def propose_options(self, name, field, options, *, turn, valid_through):
        self._refresh()
        key = self._key(name, field)
        if key is None:
            raise ValueError('该人物的这个事项尚未登记。')
        event, previous = self._record(key)
        if event is not None and previous is None:
            raise ValueError('旧值无法可靠读回，写入暂缓。')
        values = tuple(tuple(tokens) for tokens in options)
        if not values or len(set(values)) != len(values):
            raise ValueError('待定提案需要至少一项互不重复的值。')
        for value in values:
            self.store.vocab.encode(list(value), self.store.state.slots)
        pending = PendingValue(name, field, values, event, previous)
        return self._issue((key, field), pending, turn=turn, valid_through=valid_through)

    def _is_current(self, key, pending):
        return self._key(pending.name, pending.field) == key and self._record(key) == (pending.event, pending.previous)

    def open_options(self, *, turn):
        self.advance(turn)
        self._refresh()
        issued = sorted(self.active.values(), key=lambda entry: entry[0].number)
        return tuple(ActiveOption(handle, i, pending.name, pending.field, tokens)
                     for handle, pending in issued if self._is_current(handle.scope[0], pending)
                     for i, tokens in enumerate(pending.options))

    def present(self, candidate, *, turn):
        """Bind a specific option selected for the assistant's visible reply."""
        if not isinstance(candidate, ActiveOption) or candidate not in self.open_options(turn=turn):
            raise ValueError('只能展示当前仍有效的一个待定选项。')
        self._presented = PresentedOption(candidate, turn)
        return candidate

    def confirm_presented(self, *, turn, authorized, scope=None):
        """Accept a reply only against the displayed option from the previous turn."""
        self.advance(turn)
        presented = self._presented
        if presented is None:
            return 'unbound_presentation', None
        if turn == presented.turn:
            return 'not_reply_turn', None
        if turn != presented.turn + 1:
            self._presented = None
            return 'presentation_expired', None
        candidate = presented.candidate
        if scope is not None and scope != candidate.proposal.scope:
            return 'wrong_presentation_scope', None
        self._presented = None
        return self.confirm(candidate.proposal, scope=candidate.proposal.scope, turn=turn,
                            authorized=authorized, option=candidate.option)

    def confirm(self, handle, *, scope, turn, authorized, option=None):
        status, pending = self._lookup(handle, scope, turn)
        if pending is None:
            return status, None
        if authorized is not True:
            return 'held', None
        self._refresh()
        key, _ = scope
        if not self._is_current(key, pending):
            del self.active[scope]
            return 'revision_changed', None
        if option is None and len(pending.options) != 1:
            return 'unbound_option', None
        selected = 0 if option is None else option
        if type(selected) is not int or not 0 <= selected < len(pending.options):
            return 'wrong_option', None
        result = self.store.write(pending.name, pending.field, pending.options[selected],
                                  correction=pending.previous is not None)
        del self.active[scope]
        return ('unchanged' if result['status'] == 'unchanged' else 'committed'), result

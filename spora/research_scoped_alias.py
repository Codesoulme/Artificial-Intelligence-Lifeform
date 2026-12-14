"""Synthetic relation evidence. An alias belongs to one effective fact, not a dictionary."""

from .research_relation_admission import AdmissionTrace


class ScopedAliasTrace(AdmissionTrace):
    kind = 'synthetic.relation.scoped_alias.v1'

    def __init__(self):
        super().__init__()
        self.aliases = {}

    def evidence(self, entity, relation, value):
        current = self.current(entity, relation)
        if current is not None:
            return self.aliases.get(((entity, relation), current.event, value))

    def _decide(self, key, source, action, value, reference, signal):
        if action in ('confirm_alias', 'revoke_alias'):
            if value is not None or signal is not None or not reference:
                raise ValueError('An alias review must name exactly one receipt')
            if action == 'revoke_alias':
                receipt = self.receipts.get(reference)
                if source != 'user_undo' or not receipt or receipt[1] != 'linked':
                    return 'unmatched', None
                proposal = self.receipts[receipt[0]['reference']][0]
                if self.evidence(*key, proposal['value']) != reference:
                    return 'unmatched', None
                return 'revoked', None
            item = self.pending.get(reference)
            if source != 'user_confirmation' or not item or item[0] != key:
                return 'unmatched', None
            current = self.current(*key)
            if not current or item[1] != current.event:
                return 'expired', None
            return ('already_linked' if item in self.aliases else 'linked'), None

        status, effective = super()._decide(key, source, action, value, reference, signal)
        if status in ('corrected', 'pending') and self.evidence(*key, value):
            # A fresh explicit correction can supersede evidence, but requires review.
            if action == 'correct' and source == 'user_statement':
                return 'pending', None
            return 'known_alias', None
        return status, effective

    def submit(self, event, entity, relation, *, source, action, value=None, reference=None, signal=None):
        count = self.ledger.ledger_event_count
        status = super().submit(event, entity, relation, source=source, action=action,
                                value=value, reference=reference, signal=signal)
        if self.ledger.ledger_event_count == count:
            return status
        if status in ('linked', 'already_linked'):
            scope = self.pending[reference]
            self.aliases.setdefault(scope, event)
            # Co-resolve duplicate proposals, so late reviews cannot revive an old conflict.
            self.pending = {k: v for k, v in self.pending.items() if v != scope}
        elif status == 'revoked':
            self.pending = {k: v for k, v in self.pending.items() if self.aliases.get(v) != reference}
            self.aliases = {k: v for k, v in self.aliases.items() if v != reference}
        elif status in ('confirmed', 'corrected', 'restored'):
            self.aliases = {k: v for k, v in self.aliases.items() if k[0] != (entity, relation)}
        return status

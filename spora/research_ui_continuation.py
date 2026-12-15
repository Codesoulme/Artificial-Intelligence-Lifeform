"""Resume a signed UI effect without replaying the previous action."""

from dataclasses import dataclass

from .generative_ui_session import GenerativeUISession
from .research_ui_effects import LedgerEffects


@dataclass(frozen=True)
class VerifiedContinuation:
    session: GenerativeUISession
    catalog: str
    intent: str
    effect: str
    action: str
    ledger_head: str

    @classmethod
    def restore(cls, store, root, signature, *, catalog, public_key, signer):
        session = GenerativeUISession.restore(store, root)
        head = store.state.ledger_head_hash
        live = LedgerEffects([(session, signature)], catalog=catalog, public_key=public_key, signer=signer)
        context = session.model_context()
        result = context['outcome']
        intent = context['pending_action']['declared_payload'].get('intent')
        effect = result['state_code']
        if not intent or not result['applied'] or live.suggest(catalog, effect) != intent:
            raise ValueError('Unavailable UI evidence')
        if head != store.state.ledger_head_hash:
            raise ValueError('Stale UI evidence')
        return cls(session, catalog, intent, effect, context['pending_action_event_id'], head)

    def revise(self, question, spec, *, ui_instance_id):
        if self.session.current.pending_action_event_id != self.action:
            raise ValueError('Consumed UI continuation')
        # The persisted writer checks this head under the same lock as the append.
        return self.session.revise(question, spec, ui_instance_id=ui_instance_id,
                                   expected_ledger_head=self.ledger_head)

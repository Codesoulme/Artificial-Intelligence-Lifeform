"""Revocable examples of observed effects, separate from intent or approval."""

from dataclasses import dataclass
from hashlib import sha256

from .generative_ui_session import GenerativeUISession
from .research_source_receipt import canonical_payload
from .research_ui_effects import LedgerEffects


@dataclass(frozen=True)
class Example:
    catalog: str
    intent: str
    label: str
    source: str
    result: str

    def state_code(self):
        fields = (self.catalog, self.intent, self.label, self.source, self.result)
        if not all(isinstance(s, str) and s and len(s) <= 128 and s.isprintable() for s in fields):
            raise ValueError('Invalid UI demonstration')
        return sha256(canonical_payload(['spora-ui-example-v1', *fields])).hexdigest()


class Demonstrations:
    """Use one matched pair per probe input. Check signed withdrawals on every read."""

    def __init__(self, store, catalog, records, *, public_key, signer):
        self.samples = {}
        signed = []
        for row in records:
            session = GenerativeUISession.restore(store, row['root'])
            current = session.current
            sample = Example(**row['example'])
            if (sample.catalog != catalog or sample.intent in self.samples
                    or current.ui_instance_id != row['root'] or not current.outcome
                    or current.outcome['applied'] is not True
                    or current.outcome['state_code'] != sample.state_code()
                    or current.pending_action['declared_payload']['intent'] != sample.intent
                    or current.spec.as_dict()['root']['props']['label'] != sample.label):
                raise ValueError('Mismatched UI demonstration')
            self.samples[sample.intent] = sample
            signed.append((session, row['receipt']))
        if (len(self.samples) != 2 or len({s.source for s in self.samples.values()}) != 1
                or len({s.label for s in self.samples.values()}) != 2):
            raise ValueError('Expected two operations on a shared input')
        self.effects = LedgerEffects(signed, catalog=catalog, public_key=public_key, signer=signer)

    def active(self):
        live = dict(self.effects.snapshot().entries)
        if any(live.get(k) != s.state_code() for k, s in self.samples.items()):
            return ()
        return tuple(self.samples[k] for k in sorted(self.samples))

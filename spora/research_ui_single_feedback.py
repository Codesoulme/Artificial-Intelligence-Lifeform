"""Isolated two-action learner with separate execution and confirmation evidence."""

from dataclasses import dataclass
from hashlib import sha256

import torch

from .generative_ui_session import GenerativeUISession
from .research_source_receipt import (
    canonical_payload, create_ed25519_receipt, public_key_fingerprint, verify_receipt,
)
from .research_transition_bank import TransitionBank
from .research_ui_effects import LedgerEffects


def fingerprint(value):
    return sha256(canonical_payload(value)).hexdigest()


def request_key(question):
    return sha256(question.encode('utf-8')).hexdigest()


def binding(store, session, previous, question, vector, tool_receipt, catalog):
    current = session.current
    if (vector.ndim != 1 or not vector.numel() or not vector.is_floating_point()
            or not torch.isfinite(vector).all() or not vector.any()):
        raise ValueError('Invalid feedback vector')
    if (current.state_version != 1 or not current.requires_outcome or not current.outcome
            or current.outcome['applied'] is not True or not question.strip()):
        raise ValueError('Expected a completed follow-up')
    events = {e['event_id']: e for e in store.state.all_ledger_events()}
    follow = events[current.generated_event_id]['payload']
    receipt = events[follow['outcome_event_id']]
    old = receipt['payload']
    if (receipt['kind'] != 'ui.outcome' or old['applied'] is not True or old['state_code'] != previous
            or old['action_event_id'] != follow['parent_action_event_id']
            or follow['question_sha256'] != request_key(question)
            or current.pending_action['declared_payload'].get('catalog') != catalog
            or events[old['action_event_id']]['payload']['declared_payload'].get('catalog') != catalog):
        raise ValueError('Conflicting feedback context')
    return dict(format='spora-ui-confirmed-transition-v1', catalog=catalog, version=store.head_sha256,
                previous=previous, prior_action=old['action_event_id'],
                target=current.outcome['state_code'], request=request_key(question),
                previous_hash=receipt['event_hash'], outcome_hash=events[current.outcome_event_id]['event_hash'],
                vector=fingerprint(vector.tolist()), execution=fingerprint(tool_receipt))


@dataclass(frozen=True)
class Confirmation:
    question: str
    previous: str
    target: str
    sources: tuple[str, str]


class SingleFeedback:
    """Refresh one catalog from a persisted ledger, keeping unrelated history shards intact."""

    def __init__(self, catalog, effects, *, executor, reviewer, tool_name, reviewer_name):
        if (len(effects) != 2 or len(set(effects)) != 2
                or public_key_fingerprint(executor) == public_key_fingerprint(reviewer)):
            raise ValueError('Require two outcomes and independent keys')
        self.catalog = catalog
        self.effects = tuple(effects)
        self.tool = dict(catalog=catalog, public_key=executor, signer=tool_name)
        self.reviewer = dict(public_key=reviewer, expected_signer_id=reviewer_name,
                             expected_source_kind='document')
        self.banks = {}
        self.blocked = set()
        self.head = None
        self.store = None
        self.examples = {}

    def confirm(self, store, root, previous, question, vector, tool_receipt, reviewer_key):
        session = GenerativeUISession.restore(store, root)
        head = store.state.ledger_head_hash
        body = binding(store, session, previous, question, vector, tool_receipt, self.catalog)
        signature = create_ed25519_receipt(canonical_payload(body).decode(), source_kind='document',
                                           signer_id=self.reviewer['expected_signer_id'], private_key=reviewer_key)
        row = dict(root=root, previous=previous, request=body['request'], catalog=self.catalog,
                   tool=tool_receipt, confirmation=signature)
        if self._verify(store, row, question, vector) is None:
            raise ValueError('Cannot confirm withdrawn evidence')
        with store._write_lock():
            if not store.state_path.is_file() or store.state.ledger_head_hash != head:
                raise ValueError('Feedback changed during confirmation')
            event = store._append_ui_once('ui.transition_confirmed', row, source='user_confirmation',
                                          idempotency_key='transition:' + body['outcome_hash'])
            if not event['duplicate']:
                store._save()
            return event['event_id']

    def _verify(self, store, row, question, vector):
        session = GenerativeUISession.restore(store, row['root'])
        body = binding(store, session, row['previous'], question, vector, row['tool'], self.catalog)
        if (body['previous'] not in self.effects or body['target'] not in self.effects
                or not verify_receipt(row['confirmation'], canonical_payload(body).decode(), **self.reviewer)):
            raise ValueError('Invalid feedback confirmation')
        live = LedgerEffects([(session, row['tool'])], **self.tool)
        expected = session.current.pending_action['declared_payload']['intent']
        if (live.suggest(self.catalog, body['target']) != expected
                or body['prior_action'] in live._withdrawals()):
            return None
        return Confirmation(question, body['previous'], body['target'],
                            (row['tool']['receipt_id'], row['confirmation']['receipt_id']))

    def _records(self, store):
        confirmed, withdrawn = {}, {}
        for event in store.state.all_ledger_events():
            kind, payload = event['kind'], event['payload']
            if kind == 'ui.transition_confirmed' and payload['catalog'] == self.catalog:
                if event['source'] != 'user_confirmation':
                    raise ValueError('Wrong confirmation source')
                confirmed[event['event_id']] = event
            elif kind == 'ui.confirmation_withdrawn' and payload['target']['catalog'] == self.catalog:
                target = payload['target']
                ref = target['event']
                if (event['source'] != 'user_undo' or ref not in confirmed or ref in withdrawn
                        or target != self._target(store, confirmed[ref])
                        or not verify_receipt(payload['signature'], canonical_payload(target).decode(),
                                              **self.reviewer)):
                    raise ValueError('Invalid confirmation withdrawal')
                withdrawn[ref] = event['event_id']
        return confirmed, withdrawn

    def _target(self, store, event):
        return dict(format='spora-ui-confirmation-withdrawal-v1', catalog=self.catalog,
                    version=store.head_sha256, event=event['event_id'], digest=event['event_hash'])

    def withdraw(self, store, event_id, reviewer_key):
        if (public_key_fingerprint(reviewer_key.public_key())
                != public_key_fingerprint(self.reviewer['public_key'])):
            raise ValueError('Unauthorized confirmation withdrawal')
        with store._write_lock():
            if not store.state_path.is_file():
                raise ValueError('Missing feedback ledger')
            confirmed, withdrawn = self._records(store)
            if event_id not in confirmed:
                raise ValueError('Unknown confirmation')
            if event_id in withdrawn:
                return withdrawn[event_id]
            target = self._target(store, confirmed[event_id])
            signature = create_ed25519_receipt(canonical_payload(target).decode(), source_kind='document',
                                               private_key=reviewer_key, signer_id=self.reviewer['expected_signer_id'])
            event = store._append_ui_once('ui.confirmation_withdrawn', dict(target=target, signature=signature),
                                          source='user_undo', idempotency_key='unconfirm:' + fingerprint(target))
            if event['duplicate']:
                raise ValueError('Conflicting confirmation withdrawal')
            store._save()
            return event['event_id']

    def refresh(self, store, vectors):
        self.head = None
        with store._write_lock():
            if not store.state_path.is_file():
                raise ValueError('Missing feedback ledger')
            head = store.state.ledger_head_hash
            confirmed, withdrawn = self._records(store)
            records = [e['payload'] for ref, e in confirmed.items() if ref not in withdrawn]
        requests = {request_key(q): q for q in vectors}
        groups, seen = {}, set()
        for row in records:
            if row['request'] not in requests:
                raise ValueError('Missing confirmed request')
            question = requests[row['request']]
            item = self._verify(store, row, question, vectors[question])
            if item is None:
                continue
            if seen.intersection(item.sources):
                raise ValueError('Repeated transition evidence')
            seen.update(item.sources)
            groups.setdefault((item.previous, item.question), []).append(item)
        blocked = {k for k, items in groups.items() if len({e.target for e in items}) != 1}
        examples = {}
        for k, items in groups.items():
            if k not in blocked:
                examples.setdefault(k[0], []).append(items[0])
        banks = {}
        for previous, items in examples.items():
            earlier = self.examples.get(previous, [])
            if earlier and earlier == items[:len(earlier)] and self.store is store:
                model = self.banks[previous]
                items = items[len(earlier):]
            else:
                model = TransitionBank.empty(vectors[items[0].question].numel())
            for item in items:
                targets = tuple(1 if effect == item.target else -1 for effect in self.effects)
                model = model.append(item.sources, vectors[item.question], targets)
            banks[previous] = model
        with store._write_lock():
            if not store.state_path.is_file() or store.state.ledger_head_hash != head:
                raise ValueError('Feedback changed during refresh')
            self.examples, self.banks, self.blocked = examples, banks, blocked
            self.store, self.head = store, head

    def choose(self, previous, question, vector, *, extrapolate_one_class=False):
        if self.head is None or previous not in self.effects:
            raise ValueError('Unverified transition context')
        with self.store._write_lock():
            if not self.store.state_path.is_file() or self.store.state.ledger_head_hash != self.head:
                raise ValueError('Stale transition bank')
            model = self.banks.get(previous)
            if model is None or (previous, question) in self.blocked:
                return None
            items = self.examples[previous]
            known = next((i for i, item in enumerate(items) if item.question == question), None)
            if known is not None:
                if not torch.equal(model._normalize(vector[None])[0], model.keys[known]):
                    raise ValueError('Request vector changed')
            elif not extrapolate_one_class and len({item.target for item in items}) < 2:
                return None
            scores = model.score(vector[None])[0]
            if not torch.isfinite(scores).all() or scores[0] == scores[1]:
                return None
            return self.effects[int(scores.argmax())]

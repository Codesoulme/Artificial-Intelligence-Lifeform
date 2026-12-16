"""Synthetic group transitions in the existing UI ledger, never a real-world dispatch."""
from scripts import spora_reschedule as flow
from spora.research_receipt_view import ReadReceipt

KIND = 'research.action_membership.v1'


def _apply(groups, actions, change):
    if not isinstance(change, dict) or set(change) != {'action', 'before', 'after'}:
        raise ValueError('Invalid membership change')
    action, before, after = change['action'], change['before'], change['after']
    if (not isinstance(action, str) or action not in actions or groups.get(action) != before
            or not isinstance(after, str) or not after.strip() or after == before):
        raise ValueError('Invalid membership transition')
    groups[action] = after


class Membership:
    """Replay the verified ledger once. A return starts a new interval."""

    def __init__(self, events):
        self.actions = set()
        self.groups = {}
        self.heads = {}
        self.changes = []
        for index, event in enumerate(events, 1):
            if event['kind'] == 'ui.action':
                self.actions.add(event['event_id'])
            if event['kind'] != KIND:
                continue
            if event['source'] != 'system':
                raise ValueError('Invalid membership source')
            change = event['payload']
            _apply(self.groups, self.actions, change)
            if len(self.groups) == len(self.actions):
                self.heads[index] = event['event_hash']
            self.changes.append((index, change['action'], change['after']))

    def continuous(self, anchor, scope, original):
        if self.heads.get(anchor.count) != anchor.ledger_head_hash:
            raise ValueError('Incomplete or divergent membership anchor')
        initial = set()
        left = set()
        for index, action, after in self.changes:
            if index > anchor.count:
                if after != scope:
                    left.add(action)
            elif after == scope:
                initial.add(action)
            else:
                initial.discard(action)
        if initial != set(original):
            raise ValueError('Different group at membership anchor')
        return initial.isdisjoint(left)


def move(path, action, before, after, *, expected):
    """Join from None or transfer once at the given host-held boundary."""
    store = flow.store(path)
    with store._write_lock():
        summary = store.state.verify_event_ledger()
        if ReadReceipt(summary['events'], summary['head_hash']) != expected:
            raise ValueError('Stale membership write')
        history = Membership(store.state.all_ledger_events())
        change = dict(action=action, before=before, after=after)
        _apply(history.groups, history.actions, change)
        event = store._append_ui_once(KIND, change, source='system',
                                      idempotency_key=f'{KIND}:{expected.ledger_head_hash}')
        if event['duplicate']:
            raise ValueError('Repeated membership write')
        store._save()
        return ReadReceipt(expected.count+1, event['event_hash'])

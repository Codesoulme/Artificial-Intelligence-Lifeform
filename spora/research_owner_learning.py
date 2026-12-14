"""Reversible, synthetic two-mention role feedback. No event labels or profile writes."""

from collections import defaultdict
from datetime import date

import torch
from torch.nn import functional as F

from .research_evidence_owner import split
from .research_relation_chain import encode_associations
from .research_revision_ledger import verify_ledger_events
from .research_revision_state import RevisionState


class OwnerReviews:
    kind = 'synthetic.owner_feedback.v1'

    def __init__(self):
        self.ledger = RevisionState()
        self._receipts = {}
        self._latest = {}
        self._parts = {}
        self._day = None

    def submit(self, event, day, action, *, source, statement=None, mentions=None, field=None,
               effective=None, target=None, previous=None, person=None):
        if not isinstance(event, str) or not event.strip() or date.fromisoformat(day).isoformat() != day:
            raise ValueError('Expected receipt and ISO observation date')
        payload = dict(day=day, action=action, source=source, statement=statement, mentions=mentions,
                       field=field, effective=effective, target=target, previous=previous, person=person)
        if event in self._receipts:
            if self._receipts[event] != payload:
                raise ValueError('Conflicting receipt')
            return False
        if self._day and day < self._day:
            raise ValueError('Out of order')
        if action == 'observe':
            if (source != 'user_statement' or field not in ('occupation', 'residence')
                    or not isinstance(effective, str) or date.fromisoformat(effective).isoformat() != effective
                    or effective > day or not isinstance(statement, str) or not isinstance(mentions, list)
                    or not all(isinstance(n, str) for n in mentions) or len(mentions) != 2
                    or (target, previous, person) != (None, None, None)):
                raise ValueError('Expected one unlabeled observation')
            parts = split(statement, mentions)
            if len(parts) != 1 or len(parts[0].people) != 2:
                raise ValueError('Expected exactly two named participants')
            payload['mentions'] = list(mentions)
        else:
            if (not isinstance(target,str) or target not in self._parts or self._latest.get(target) != previous
                    or (statement, mentions, field, effective) != (None, None, None, None)):
                raise ValueError('Missing observation or stale predecessor')
            if action == 'confirm':
                if source != 'user_confirmation' or person not in self._parts[target].people:
                    raise ValueError('Unbound confirmation')
            elif (action != 'revoke' or source != 'user_undo' or person is not None or not previous
                    or self._receipts[previous]['action'] != 'confirm'):
                raise ValueError('Expected an active confirmation to revoke')
        self.ledger.append_ledger_event(self.kind,payload,source='system',confidence=0.,
                                        event_id=event,idempotency_key=event)
        self._receipts[event] = payload
        if action == 'observe':
            self._parts[event] = parts[0]
        else:
            self._latest[target] = event
        self._day = day
        return True

    def support(self, *, known_by=None):
        if known_by is not None and date.fromisoformat(known_by).isoformat() != known_by:
            raise ValueError('Invalid knowledge date')
        latest = {p['target']:e for e,p in self._receipts.items() if p['target'] is not None
                  and (known_by is None or p['day'] <= known_by)}
        grouped = defaultdict(list)
        for target, receipt in latest.items():
            p = self._receipts[receipt]
            if p['action'] == 'confirm':
                part = self._parts[target]
                grouped[part.masked].append((receipt,part.people.index(p['person'])))
        # Keep contradictory experiences in history, but give neither a shared role parameter.
        return {text:(rows[0][1],tuple(r for r,_ in rows)) for text,rows in grouped.items()
                if len({label for _,label in rows}) == 1}

    @classmethod
    def replay(cls, events):
        verify_ledger_events(events)
        result = cls()
        for row in events:
            if (row['kind'] != cls.kind or row['source'] != 'system' or row['confidence'] != 0.
                    or row['event_id'] != row['idempotency_key'] or not result.submit(row['event_id'],**row['payload'])
                    or result._receipts[row['event_id']] != row['payload']):
                raise ValueError('Foreign or invalid role evidence')
        result.ledger.restore_ledger({**result.ledger.ledger_snapshot(),'ledger_events':list(events),
            'ledger_head_hash':events[-1]['event_hash'] if events else ''})
        result.ledger.verify_event_ledger()
        return result


def enrolled_owner(part, decision, directory):
    """All mentions, even strangers, must participate before looking up a unique account."""
    if len(part.people) != 2 or decision not in (0,1):
        return None
    keys = directory.get(part.people[decision], ())
    return keys[0] if len(keys) == 1 else None


class LocalRoles:
    """Compare a nearest-example vote and protected score edits in the same neighborhood."""

    def __init__(self, base, anchors, features, support):
        self.base, self.anchors = base, anchors
        self.bank = None
        self.sources = tuple(support)
        if not support:
            return
        x = torch.stack([features[t] for t in support])
        if (x.ndim != 2 or x.shape[1] != base.shape[0] or not torch.isfinite(x).all()
                or not torch.allclose(x.norm(dim=1),torch.ones(len(x)),atol=1e-5)):
            raise ValueError('Invalid role features')
        # Remove directions spanned by the original examples, without a width x width projection.
        _, s, vh = torch.linalg.svd(anchors.double(), full_matrices=False)
        basis = vh[s > 1e-8]
        residual = (x.double() - x.double() @ basis.T @ basis).float()
        norm = residual.norm(dim=1)
        valid = norm > 1e-5
        if not valid.any():
            self.sources = ()
            return
        self.sources = tuple(k for k,keep in zip(support,valid) if keep)
        self.keys = x[valid]
        self.labels = torch.tensor([support[t][0] for t in self.sources])
        desired = F.one_hot(self.labels,3).float() - self.keys @ base
        self.bank = encode_associations(residual[valid], desired / norm[valid,None], ridge=.001)

    def read(self, x):
        if x.ndim != 1 or not torch.isfinite(x).all() or not torch.isclose(x.norm(),x.new_tensor(1.),atol=1e-5):
            raise ValueError('Invalid query')
        scores = x @ self.base
        parent = int(scores.argmax())
        if self.bank is not None:
            sim, i = (self.keys @ x).max(0)
            if sim > (self.anchors @ x).max() + 1e-6:
                return dict(parent=parent, nearest=int(self.labels[i]),
                            local=int((scores + self.bank.read(x)).argmax()), nearest_key=self.sources[i])
        return dict(parent=parent, nearest=parent, local=parent, nearest_key=None)

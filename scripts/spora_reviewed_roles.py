"""Isolated owner readout derived only from current, reviewed structured corrections."""
from contextlib import ExitStack
import json
import sqlite3

from spora.event_ledger import canonical, digest
from spora.research_evidence_owner import split
from spora.research_feedback_permission import fingerprint
from spora.research_owner_learning import LocalRoles

ROUTE = 'synthetic_owner_readout_v1'


def question(text, people):
    return canonical(dict(task=ROUTE, statement=text, participants=list(people)))


def decision(person):
    return canonical(dict(owner=person))


def support(state):
    grouped = {}
    for pin, item in state.active().items():
        if item['scope'] != 'correction':
            continue
        ref = item['observation']
        target = state.book.index[ref]
        row = state.records[target.generation]
        if row.get('provenance_route') != ROUTE:
            continue
        request = json.loads(row['user_input'])
        text, people = request['statement'], request['participants']
        if (not isinstance(people, list) or len(people) != 2
                or question(text, people) != row['user_input']):
            raise ValueError('Unexpected owner task')
        part, = split(text, people)
        if not part.masked or list(part.people) != people:
            raise ValueError('Unbound participant order')
        answers = [decision(person) for person in (*people, None)]
        label = state.book.notes[ref]['text']
        if label not in answers or row['answer'] not in answers:
            raise ValueError('Expected an explicit owner or unresolved decision')
        grouped.setdefault(part.masked, []).append((answers.index(label), pin, ref))
    # A disagreement suspends the shared direction; one surviving agreement still has its own lineage.
    return {frame: (items[0][0], tuple(sorted((p, r) for _, p, r in items)))
            for frame, items in sorted(grouped.items()) if len({label for label, _, _ in items}) == 1}


def tensors(reader):
    values = [reader.base, reader.anchors]
    if reader.bank is not None:
        values.extend([reader.bank.keys, reader.bank.values, reader.keys, reader.labels])
    return fingerprint([(str(x.dtype), list(x.shape), digest(x.contiguous().numpy().tobytes())) for x in values])


class ReviewedRoles:
    """One in-memory candidate. Rebuild on restart instead of loading unauthenticated weights."""

    def __init__(self, service, base, anchors, features):
        self.service = service
        self._inputs = (base.detach().clone(), anchors.detach().clone(),
                        {k: v.detach().clone() for k, v in features.items()})
        self._reader = self._handle = self._support = None

    def _current(self, pins):
        # Use the same lock order as Review.accept. No writer locks during tensor computation.
        with ExitStack() as stack:
            for suffix in ('.generation.sqlite3', '.explicit.sqlite3'):
                path = self.service.journal.with_suffix(suffix)
                db = sqlite3.connect(path.resolve().as_uri()+'?mode=rw', uri=True)
                stack.callback(db.close)
                db.execute('BEGIN IMMEDIATE')
            return support(self.service._read(pins))

    def prepare(self, pins):
        current = self._current(pins)
        if current != self._support:
            reader = LocalRoles(*self._inputs, current)
            if tuple(current) != reader.sources:
                raise ValueError('Feedback has no usable direction outside protected anchors')
            handle = fingerprint(dict(route=ROUTE, support=current, weights=tensors(reader)))
            if self._current(pins) != current:
                raise ValueError('Sources changed during fitting')
            self._reader, self._support, self._handle = reader, current, handle
        return self._handle

    def read(self, pins, handle, queries):
        reader = self._reader
        if reader is None or handle != self._handle or self._current(pins) != self._support:
            raise ValueError('Stale candidate')
        predictions = [reader.read(x) for x in queries]
        weights = tensors(reader)
        if (reader is not self._reader or handle != self._handle
                or handle != fingerprint(dict(route=ROUTE, support=self._support, weights=weights))
                or self._current(pins) != self._support):
            raise ValueError('Candidate changed during read')
        return dict(handle=handle, weights=weights, predictions=predictions,
                    dependencies=sorted(p for _, pairs in self._support.values() for p, _ in pairs))

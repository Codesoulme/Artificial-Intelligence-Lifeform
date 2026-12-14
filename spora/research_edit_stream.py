"""Incremental, ledger-bound projection of reviewed synthetic edits into disposable weights."""

from dataclasses import replace

from .research_local_edits import edit_key, fit_local, local_read, reviewed_pairs


class EditStream:
    def __init__(self, heads):
        self.heads = heads
        self.packet = {}
        self._active = {}
        self._offset = 0
        self._hash = ''

    def refresh(self, trace, observations):
        """Invalidate expired training receipts, then replace only affected parameter groups."""
        ledger = trace.ledger
        if self._offset and (len(ledger.ledger_events) < self._offset or
                             ledger.ledger_events[self._offset - 1]['event_hash'] != self._hash):
            raise ValueError('Unrelated or rolled back ledger; rebuild the stream')
        if not self._active.keys() <= observations.keys():
            raise ValueError('Missing previously registered observations')
        visible = {k: v for k, v in observations.items() if k in trace.receipts}
        current = {p.receipt: p for p in reviewed_pairs(trace, visible)}
        for receipt in current.keys() & self._active.keys():
            if not current[receipt].feature.equal(self._active[receipt].feature):
                raise ValueError('Changed feature for the same review')
            current[receipt] = self._active[receipt]
        for receipt in current.keys() - self._active.keys():
            row = current[receipt]
            current[receipt] = replace(row, feature=row.feature.detach().clone())
        dirty = set()
        for k in current.keys() ^ self._active.keys():
            row = current.get(k) or self._active[k]
            dirty.add(edit_key(row.field, row.before, row.after))
        dirty.discard(None)
        if dirty:
            rows = [p for p in current.values() if edit_key(p.field, p.before, p.after) in dirty]
            fresh = fit_local(self.heads, rows)
            self.packet = {k: v for k, v in self.packet.items() if k not in dirty} | fresh
        self._active = current
        self._offset = ledger.ledger_event_count
        self._hash = ledger.ledger_head_hash
        return dirty

    def read(self, trace, field, before, after, feature):
        if trace.ledger.ledger_head_hash != self._hash:
            raise ValueError('Stale evidence: refresh before use')
        return local_read(self.packet, self.heads, field, before, after, feature)

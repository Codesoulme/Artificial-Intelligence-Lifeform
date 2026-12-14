"""Observe local generation outside the model. A transcript is not a causal proof."""
from pathlib import Path
from uuid import uuid4

from spora.event_ledger import EventLedger, canonical, digest


def value_witness(event):
    return dict(kind=event['kind'], sha256=digest(canonical(event).encode('utf-8')))


def witness_value(path, journal, event):
    """Commit before JSONL append. A torn pair remains visible to offline verification."""
    if not Path(path).is_file():
        raise ValueError('Generation ledger unavailable')
    with EventLedger.open(path) as ledger:
        payload = value_witness(event)
        if ledger.connection.execute("SELECT 1 FROM events WHERE kind='value.witness' LIMIT 1").fetchone() is None:
            prior = journal.read_bytes() if journal.exists() else b''
            if prior and not prior.endswith(b'\n'):
                raise ValueError('Incomplete historical journal')
            payload['prior'] = dict(bytes=len(prior), sha256=digest(prior))
        ledger.append('value.witness', payload, event_id=uuid4().hex, source='runtime')


def marker(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1 or tokenizer.decode(ids, skip_special_tokens=False) != text:
        raise ValueError('Expected a single native reasoning delimiter')
    return ids[0]


def split_output(tokenizer, tokens, native):
    eos = tokenizer.eos_token_id
    ended = eos in tokens
    ids = tokens[:tokens.index(eos)] if ended else tokens
    boundary = None
    reason = None
    if not native:
        status = 'runtime_closed'
    else:
        close = marker(tokenizer, '</think>')
        if marker(tokenizer, '<think>') in ids or ids.count(close) > 1:
            status = 'ambiguous'
            ids = []
        elif close not in ids:
            status = 'unclosed'
            reason = tokenizer.decode(ids, skip_special_tokens=False)
            ids = []
        else:
            boundary = ids.index(close)
            reason = tokenizer.decode(ids[:boundary], skip_special_tokens=False)
            status = 'observed' if reason.strip() else 'empty'
            ids = ids[boundary+1:]
    return dict(status=status, reasoning=reason, boundary=boundary, ended=ended,
                answer=tokenizer.decode(ids, skip_special_tokens=True).strip())


class GenerationTrace:
    """HF streamer: commit each native boundary before decoding the next token."""

    def __init__(self, path, tokenizer, prompt, *, native, count, streamed, context):
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.close = marker(tokenizer, '</think>')
        self.prompt = prompt
        self.native = native
        self.streamed = streamed
        self.turn = uuid4().hex
        self.rows = [[] for _ in range(count)]
        self.started = self.ended = False
        factory = EventLedger.open if self.path.exists() else EventLedger.create
        with factory(self.path) as ledger:
            ledger.verify()
            ledger.append('generation.start', dict(prompt=prompt, native=native, count=count,
                          streamed=streamed, context=context), event_id=self.turn, source='runtime')

    def _append(self, kind, payload):
        with EventLedger.open(self.path) as ledger:
            return ledger.append('generation.'+kind, dict(turn=self.turn, **payload),
                                 event_id=uuid4().hex, source='runtime')

    def put(self, value):
        ids = value.tolist()
        if not self.started:
            if ids != [self.prompt] * len(self.rows):
                raise ValueError('Generation prompt changed')
            self.started = True
            return
        if self.ended or len(ids) != len(self.rows):
            raise ValueError('Unexpected generation stream')
        for i, (row, token) in enumerate(zip(self.rows, ids, strict=True)):
            row.append(token)
            if self.native and token == self.close:
                self._append('boundary', dict(candidate=i, prefix=row))

    def end(self):
        self.ended = True

    def finish(self, output):
        if len(output) != len(self.rows) or any(r[:len(self.prompt)] != self.prompt for r in output):
            raise ValueError('Unexpected generation result')
        rows = [r[len(self.prompt):] for r in output]
        if self.streamed and (not self.ended or not self.started or rows != self.rows):
            raise ValueError('Generation disagrees with live stream')
        self.rows = rows
        self.outputs = [split_output(self.tokenizer, row, self.native) for row in rows]
        return self.outputs

    def commit(self, selected):
        receipt = self._append('finish', dict(tokens=self.rows, outputs=self.outputs, selected=selected))
        return dict(turn=self.turn, event_hash=receipt['event_hash'],
                    capture='stream' if self.streamed else 'returned_sequences',
                    native=self.native, candidates=self.outputs, selected=selected,
                    faithfulness='untested')

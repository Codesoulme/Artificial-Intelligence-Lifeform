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

    def __init__(self, path, tokenizer, prompt, *, native, count, streamed, context, witness=None):
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.close = marker(tokenizer, '</think>')
        self.prompt = prompt
        self.native = native
        self.streamed = streamed
        self.witness = witness
        self.turn = uuid4().hex
        self.rows = [[] for _ in range(count)]
        self.started = self.ended = False
        self.aborted = False
        self.witness_start = None
        if witness is not None:
            self.witness_start, self.witness = witness.start(
                input_sha256=digest(canonical(prompt).encode('utf-8')),
                model_sha256=context.get('base_sha256', ''),
                configuration_sha256=digest(canonical(context.get('options', {})).encode('utf-8')),
                context_sha256=digest(canonical(context).encode('utf-8')),
                candidate_count=count, native=native, streamed=streamed)
        factory = EventLedger.open if self.path.exists() else EventLedger.create
        with factory(self.path) as ledger:
            ledger.verify()
            ledger.append('generation.start', dict(prompt=prompt, native=native, count=count,
                          streamed=streamed, context=context, witness=self.witness_start),
                         event_id=self.turn, source='runtime')

    def _append(self, kind, payload):
        with EventLedger.open(self.path) as ledger:
            return ledger.append('generation.'+kind, dict(turn=self.turn, **payload),
                                 event_id=uuid4().hex, source='runtime')

    def put(self, value):
        ids = value.tolist()
        if self.aborted:
            raise ValueError('Generation was abandoned')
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
        if self.aborted:
            raise ValueError('Generation was abandoned')
        if len(output) != len(self.rows) or any(r[:len(self.prompt)] != self.prompt for r in output):
            raise ValueError('Unexpected generation result')
        rows = [r[len(self.prompt):] for r in output]
        if self.streamed and (not self.ended or not self.started or rows != self.rows):
            raise ValueError('Generation disagrees with live stream')
        self.rows = rows
        self.outputs = [split_output(self.tokenizer, row, self.native) for row in rows]
        return self.outputs

    def commit(self, selected):
        if self.aborted:
            raise ValueError('Generation was abandoned')
        payload = dict(tokens=self.rows, outputs=self.outputs, selected=selected)
        witness_finish = None
        if self.witness is not None:
            witness_finish, self.witness = self.witness.finish(
                self.witness_start,
                output_sha256=digest(canonical(payload).encode('utf-8')),
                selected=selected, candidate_count=len(self.rows))
        receipt = self._append('finish', dict(**payload, witness=witness_finish))
        result = dict(turn=self.turn, event_hash=receipt['event_hash'],
                      capture='stream' if self.streamed else 'returned_sequences',
                      native=self.native, candidates=self.outputs, selected=selected,
                      faithfulness='untested')
        if witness_finish is not None:
            result['witness'] = witness_finish
        return result

    def abandon(self, reason):
        """Close an interrupted turn as permanently unusable evidence."""
        if self.aborted:
            raise ValueError('Generation was already abandoned')
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('Abandonment reason must be non-empty')
        witness_abandon = None
        if self.witness is not None:
            witness_abandon, self.witness = self.witness.abandon(
                self.witness_start,
                reason_sha256=digest(reason.encode('utf-8')),
            )
        receipt = self._append('abandon', dict(
            reason=reason,
            reason_sha256=digest(reason.encode('utf-8')),
            witness=witness_abandon,
        ))
        self.aborted = True
        return receipt

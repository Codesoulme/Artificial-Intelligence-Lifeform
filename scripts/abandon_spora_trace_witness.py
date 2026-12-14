"""Permanently close a persisted witness turn left open by a hard interruption."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.event_ledger import EventLedger, canonical
from spora.trace_witness import SubprocessWitness, digest
from spora.trace_witness import verify_chain


def _witness_digest(receipt):
    return digest(canonical(receipt).encode('utf-8'))


def _open_start(events):
    starts = {}
    for event in events:
        body = event['payload']
        if event['kind'] == 'generation.start' and body.get('witness') is not None:
            starts[event['event_id']] = body['witness']
        elif event['kind'] in {'generation.finish', 'generation.abandon'}:
            starts.pop(body['turn'], None)
    if len(starts) != 1:
        raise ValueError('Expected exactly one open witnessed generation')
    return next(iter(starts.items()))


def _save_record(path, receipt, fingerprint):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps({
        'format': 'spora-trace-abandon-record-v1',
        'receipt': receipt,
        'fingerprint': fingerprint,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--private-key', type=Path, required=True)
    parser.add_argument('--public-key', type=Path, required=True)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--recovery-record', type=Path)
    parser.add_argument('--reason', required=True)
    args = parser.parse_args()
    if not args.reason.strip():
        parser.error('--reason must be non-empty')
    record = args.recovery_record or args.ledger.with_name(args.ledger.name + '.abandon.json')
    with EventLedger.open(args.ledger) as ledger:
        ledger.verify()
        events = ledger.events()
        start_event_id, start_receipt = _open_start(events)
    command = [
        sys.executable,
        str(Path(__file__).resolve().with_name('spora_trace_witness_authority.py')),
        '--state', str(args.state), '--private-key', str(args.private_key),
        '--public-key', str(args.public_key),
    ]
    witness = SubprocessWitness(command)
    try:
        if record.exists():
            saved = json.loads(record.read_text(encoding='utf-8'))
            receipt = saved['receipt']
            if saved.get('fingerprint') != witness.fingerprint:
                raise ValueError('Recovery record uses a different witness key')
        else:
            receipt, _ = witness.recover(reason_sha256=digest(args.reason.encode('utf-8')))
            if receipt.get('start') != _witness_digest(start_receipt):
                raise ValueError('Recovered witness does not match the open generation')
            _save_record(record, receipt, witness.fingerprint)
        reason_sha256 = digest(args.reason.encode('utf-8'))
        if receipt.get('reason_sha256') != reason_sha256:
            raise ValueError('Recovery reason differs from the signed abandonment')
        with EventLedger.open(args.ledger) as ledger:
            ledger.verify()
            events = ledger.events()
            current_start_event_id, current_start = _open_start(events)
            if current_start_event_id != start_event_id or current_start != start_receipt:
                raise ValueError('Open generation changed during recovery')
            trace_witnesses = [event['payload']['witness'] for event in events
                               if event['kind'].startswith('generation.')
                               and event['payload'].get('witness') is not None]
            verify_chain([*trace_witnesses, receipt], witness.public_key)
            result = ledger.append(
                'generation.abandon',
                dict(turn=start_event_id, reason=args.reason,
                     reason_sha256=reason_sha256, witness=receipt),
                event_id='abandon-' + _witness_digest(receipt),
                source='runtime',
            )
            ledger.verify()
        print(json.dumps({
            'receipt': receipt,
            'fingerprint': witness.fingerprint,
            'ledger_event': result,
        }, ensure_ascii=False))
    finally:
        witness.close()


if __name__ == '__main__':
    main()

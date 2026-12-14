"""Check an expanding ledger against a separately pinned, previously observed prefix."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.verify_spora_generation_trace import check_seal, seal_snapshot, verify
from spora.event_ledger import EventLedger, digest

FORMAT = 'spora-trace-prefix-v1'


def observe(path, tokenizer, *, journal=None, previous=None, pin=None):
    if (previous is None) != (pin is None):
        raise ValueError('Supply both previous checkpoint and independent fingerprint')
    n = 0
    if previous is not None:
        old = previous['statement']
        check_seal(old, previous['seal'], pin)
        if old['format'] != FORMAT or (old['journal_bytes'] is None) != (journal is None):
            raise ValueError('Changed checkpoint scope')
        n = old['snapshot']['events']
        if type(n) is not int or n < 1:
            raise ValueError('Invalid checkpoint size')

    snapshot = verify(path, tokenizer, journal=journal)['snapshot']
    # The old verifier is source-pinned by the replay corpus. Bind this second
    # read to its exact snapshot before using any intermediate event hashes.
    with EventLedger.open(path) as ledger:
        ledger.connection.execute('BEGIN')
        chain = ledger.verify()
        events = ledger.events()
    if any(snapshot[k] != v for k, v in chain.items()):
        raise ValueError('Ledger changed during verification')
    if any(e['seq'] != i for i, e in enumerate(events, 1)):
        raise ValueError('Nonconsecutive ledger sequence')
    if n and (len(events) < n or events[n-1]['event_hash'] != old['snapshot']['head_hash']):
        raise ValueError('Rollback or replacement of previously observed events')

    size = None
    if journal is not None:
        data = Path(journal).read_bytes()
        if digest(data) != snapshot['journal_sha256']:
            raise ValueError('Journal changed during verification')
        size = len(data)
        if n:
            prior = old['journal_bytes']
            if not 0 <= prior <= size or digest(data[:prior]) != old['snapshot']['journal_sha256']:
                raise ValueError('Previously observed journal bytes changed')
            added = sum(e['kind'] == 'value.witness' for e in events[n:])
            if len(data[prior:].splitlines()) != added:
                raise ValueError('Unwitnessed journal extension')
    statement = dict(format=FORMAT, snapshot=snapshot, journal_bytes=size, previous_fingerprint=pin)
    return statement, len(events)-n


def checkpoint(statement):
    seal, fingerprint = seal_snapshot(statement)
    return dict(statement=statement, seal=seal), fingerprint


def main():
    from transformers import AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('--journal', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--initialize', action='store_true', help='Start a new trust history, never a recovery')
    mode.add_argument('--previous', type=Path)
    parser.add_argument('--trusted-fingerprint')
    parser.add_argument('--issue', type=Path, help='Write a new checkpoint; keep the new fingerprint separately')
    args = parser.parse_args()
    if bool(args.previous) != bool(args.trusted_fingerprint) or (args.initialize and not args.issue):
        parser.error('Require --previous with --trusted-fingerprint, or --initialize with --issue')
    previous = json.loads(args.previous.read_bytes()) if args.previous else None
    if args.previous and not isinstance(previous, dict):
        raise ValueError('Missing checkpoint')
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    statement, added = observe(args.path, tok, journal=args.journal, previous=previous, pin=args.trusted_fingerprint)
    total = statement['snapshot']['events']
    report = dict(previously_pinned_events=total-added, new_events=added, events=total,
                  status='unanchored_extension' if added else 'exact_match', faithfulness='untested')
    if args.issue:
        if not added:
            raise ValueError('No new events to checkpoint')
        document, pin = checkpoint(statement)
        with args.issue.open('x', encoding='utf-8') as out:
            json.dump(document, out, indent=2, allow_nan=False)
        report.update(status='issued_pending_external_pin', pin_separately=pin)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

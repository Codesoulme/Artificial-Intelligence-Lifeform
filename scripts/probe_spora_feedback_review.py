"""Rehearse isolated review of synthetic notes. Only the fixture uses a throwaway signing key."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_feedback_permission as prior
from scripts import spora_feedback_review as review
from spora import research_source_receipt as receipts
from spora.event_ledger import canonical, digest
from spora.research_feedback_permission import fingerprint, supported

SOURCE = ROOT/'runs/research/spora-explicit-feedback-v1-20261215/isolated.jsonl'
EXPECTED = 'ca2349df501c4d810375f56acdfe72195e613721edd176c6fe47903fc2f07102'


def simulate(service, pins, card, displayed_digest, key):
    content = service.recheck(pins, card, displayed_digest)
    checked = json.loads(content)
    receipt = receipts.create_ed25519_receipt(content, source_kind='document', private_key=key,
                                               signer_id=review.FORMAT)
    body = checked['decision']
    return dict(ref=body['evidence']['observation'], action=body['action'], trace=checked['trace'],
                feedback=checked['feedback'], receipt=receipt)


def exercise(journal, tok, pins, saved):
    key = None if saved else prior.Ed25519PrivateKey.generate()
    public = prior.audit.Ed25519PublicKey.from_public_bytes(bytes.fromhex(saved['public'])) if saved else key.public_key()
    service = review.Review(journal, tok, public)
    _, notes, _ = review.load(journal, tok, trace_head=pins.trace, feedback_head=pins.feedback)
    refs = list(notes.index)
    if len(refs) != 6:
        raise ValueError('Expected the original synthetic observations')
    actions = [(0, 'allow'), (4, 'allow'), (3, 'allow'), (4, 'withdraw')]
    heads = []
    if not saved:
        for i, action in actions:
            card = service.prepare(pins, refs[i], action)
            if not heads:
                # The earlier fixture repeats a correction on a different turn, then supersedes it.
                second = notes.notes[refs[1]]
                if second['text'] != card['text'] or second['generation'] == card['decision']['evidence']['generation']:
                    raise ValueError('Expected identical feedback on distinct turns')
                try:
                    service.prepare(pins, refs[1], 'allow')
                except ValueError as exc:
                    if 'Superseded' not in str(exc):
                        raise
                else:
                    raise ValueError('Superseded same-text observation was reusable')
            envelope = simulate(service, pins, card, fingerprint(card), key)
            if len(service.active(pins)) != len(heads):
                raise ValueError('Signing alone changed permission state')
            head, duplicate = service.accept(pins, envelope)
            if duplicate or service.accept(pins, envelope) != (head, True):
                raise ValueError('Retry did not recover the same acknowledgement')
            heads.append(head)
            pins = replace(pins, decision=head)
    else:
        heads = saved['heads']
        pins = replace(pins, decision=heads[-1])
    events = review._events(service.path)
    if (heads != [e['event_id'] for e in events]
            or [(e['payload']['ref'], e['payload']['action']) for e in events] != [(refs[i], a) for i, a in actions]):
        raise ValueError('Unexpected review history')
    active = service.active(pins)
    dependencies = [(heads[i], refs[j], notes.index[refs[j]].scope) for i, (j, _) in enumerate(actions[:3])]
    if (set(active) != {heads[0], heads[2]} or supported(active, dependencies[:2])
            or not supported(active, dependencies[::2])):
        raise ValueError('Wrong dependency after withdrawal')
    return dict(synthetic=True, publishable=False, trace=pins.trace, feedback=pins.feedback, heads=heads,
                public=public.public_bytes(prior.Encoding.Raw, prior.PublicFormat.Raw).hex(), eligible=len(active))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--verify', metavar='RESULT_SHA256')
    args = parser.parse_args()
    source = SOURCE.with_name('result.json').read_bytes()
    if digest(source) != EXPECTED:
        raise ValueError('Unexpected source results')
    base = json.loads(source)
    pins = review.Heads(base['trace_head'], base['feedback_head'], '')
    tok = prior.audit.tokenizer()
    journal, result = args.root/'isolated.jsonl', args.root/'result.json'
    saved = None
    if args.verify:
        data = result.read_bytes()
        if digest(data) != args.verify:
            raise ValueError('Changed review results')
        saved = json.loads(data)
    else:
        args.root.mkdir(exist_ok=False)
        for suffix in (prior.TRACE, '.explicit.sqlite3'):
            prior.audit.copy_ledger(SOURCE.with_suffix(suffix), journal.with_suffix(suffix))
        journal.write_bytes(SOURCE.read_bytes())
    snapshot, _ = prior.audit.verified_index(journal, tok, expected_head=pins.trace)
    prior.check_seal(snapshot, json.loads(prior.SOURCE.with_name('witness.json').read_bytes()), prior.PIN)
    report = exercise(journal, tok, pins, saved)
    paths = [Path(__file__), Path(review.__file__), Path(receipts.__file__)]
    report['sources'] = {p.name: digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in paths}
    for name, expected in base['sources'].items():
        path = next(folder/name for folder in (ROOT/'scripts', ROOT/'spora') if (folder/name).is_file())
        if digest(path.read_bytes().replace(b'\r\n', b'\n')) != expected:
            raise ValueError('Changed source dependency: '+name)
    if saved is not None:
        if canonical(report) != canonical(saved):
            raise ValueError('Replay drift')
    else:
        with result.open('x', encoding='utf-8') as stream:
            stream.write(canonical(report))
    print(digest(result.read_bytes()), 'decisions', len(report['heads']), 'eligible', report['eligible'])


if __name__ == '__main__':
    main()

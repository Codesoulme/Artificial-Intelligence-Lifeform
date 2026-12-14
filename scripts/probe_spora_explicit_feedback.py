"""Rehearse targeted notes on two witnessed turns; only write to a new isolated directory."""
import argparse
from io import StringIO
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_feedback_permission as prior
from scripts import spora_feedback as cli
from spora import research_explicit_feedback as explicit
from spora.event_ledger import canonical, digest
from spora.research_feedback_permission import fingerprint, sign, statement


def exercise(journal, tok, before, saved):
    parser = cli.parser()

    def run(*args, text=''):
        return cli.run(parser.parse_args([str(journal), *args]), tok, StringIO(text))

    listing = run('list')
    first, second = (row['generation'] for row in listing['turns'])
    if listing['trace_head'] != before['head_hash']:
        raise ValueError('Different source trace')
    steps = [
        ('note', second, 'correction', None, '记录日期是周三。'),
        ('note', first, 'correction', None, '记录日期是周三。'),
        ('note', first, 'preference', None, '更喜欢短段落。'),
        ('note', first, 'outcome', None, '测试结果未达预期。'),
        ('note', first, 'correction', 1, '记录日期是周四。'),
        ('withdraw', first, 'preference', 2, ''),
    ]
    notes = []
    if saved is None:
        for i, (action, generation, scope, previous, text) in enumerate(steps):
            args = [action, generation, scope, '--previous', notes[previous] if previous is not None else 'new',
                    '--trace-head', before['head_hash']]
            if scope == 'outcome':
                args += ['--outcome', 'failure']
            receipt = run(*args, text=text)
            if receipt['duplicate'] or not receipt['current']:
                raise ValueError('Unexpected submission')
            notes.append(receipt['note'])
            if i == 1:
                retry = run(*args, text=text)
                if not retry['duplicate'] or retry['note'] != notes[1]:
                    raise ValueError('Retry created a second note')
    trace, book, _ = cli.load(journal, tok, trace_head=before['head_hash'],
                              feedback_head=saved['feedback_head'] if saved else None)
    refs = list(book.index)
    if len(set(refs)) != 6 or (notes and notes != refs):
        raise ValueError('Unexpected feedback count')
    for i, (action, generation, scope, previous, text) in enumerate(steps):
        expected = dict(generation=generation, scope=scope, action=action, text=text or None,
                        previous=refs[previous] if previous is not None else None,
                        outcome='failure' if scope == 'outcome' else None)
        if book.notes[refs[i]] != expected:
            raise ValueError('Unexpected replayed note')
    if [i for i, ref in enumerate(refs) if book.current(ref)] != [0, 3, 4]:
        raise ValueError('Wrong current observations')
    pins = ['--trace-head', trace, '--feedback-head', book.head]
    review = run('review', refs[4], *pins)['unsigned_evidence']
    if review['generation'] != first or review['scope'] != 'correction':
        raise ValueError('Wrong review target')
    decisions = journal.with_name('decisions.json')
    if saved is None:
        key = prior.Ed25519PrivateKey.generate()
        public = key.public_key().public_bytes(prior.Encoding.Raw, prior.PublicFormat.Raw).hex()
        entries = []
        for i in (0, 1, 2, 3, 4):
            row = book.index[refs[i]]
            body = statement(row, row.scope, 'replace' if i == 4 else 'allow',
                             previous=fingerprint(entries[1]) if i == 4 else None,
                             parent=fingerprint(entries[-1]) if entries else '')
            entries.append(sign(body, key))
        with decisions.open('x', encoding='utf-8') as stream:
            stream.write(canonical(entries))
        head = fingerprint(entries[-1])
    else:
        public, head = saved['public'], saved['decision_head']
    result = run('verify', *pins, '--decisions', str(decisions), '--public-key', public, '--decision-head', head)
    if result['eligible'] != 3:
        raise ValueError('Replaced or withdrawn permission remained active')
    return dict(synthetic=True, publishable=False, feedback_head=book.head, trace_head=trace,
                public=public, decision_head=head, eligible=result['eligible'], observations=len(refs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--verify', metavar='RESULT_SHA256')
    args = parser.parse_args()
    journal, path = args.root/'isolated.jsonl', args.root/'result.json'
    tok = cli.audit.tokenizer()
    original, _ = cli.audit.verified_index(prior.SOURCE, tok)
    prior.check_seal(original, json.loads(prior.SOURCE.with_name('witness.json').read_bytes()), prior.PIN)
    saved = None
    if args.verify:
        data = path.read_bytes()
        if digest(data) != args.verify:
            raise ValueError('Changed result')
        saved = json.loads(data)
    else:
        args.root.mkdir(exist_ok=False)
        cli.audit.copy_ledger(prior.SOURCE.with_suffix(prior.TRACE), journal.with_suffix(prior.TRACE))
        journal.write_bytes(prior.SOURCE.read_bytes())
    report = exercise(journal, tok, original, saved)
    if cli.audit.verified_index(journal, tok)[0] != original:
        raise ValueError('Original evidence changed')
    paths = [Path(__file__), Path(cli.__file__), Path(explicit.__file__), Path(cli.audit.__file__),
             Path(cli.audit.permission.__file__), Path(prior.__file__), ROOT/'spora/event_ledger.py',
             ROOT/'scripts/verify_spora_generation_trace.py']
    report['sources'] = {p.name: digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in paths}
    if args.verify:
        if canonical(report) != canonical(saved):
            raise ValueError('Replay drift')
    else:
        with path.open('x', encoding='utf-8') as stream:
            stream.write(canonical(report))
    print(digest(path.read_bytes()), 'synthetic notes', report['observations'], 'eligible', report['eligible'])


if __name__ == '__main__':
    main()

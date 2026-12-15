"""Create an isolated, reversible synthetic record of two-way UI choices."""

import argparse
from pathlib import Path
from shutil import copyfile

from scripts import capture_spora_ui_roles as capture


single = capture.single
demo = single.demo
STAGES = ('simple', 'full', 'reverted', 'empty')


def collect(folder):
    rows = capture.groups()['practice']
    vectors = capture.features(folder)
    out = folder / 'feedback'
    out.mkdir(exist_ok=False)
    tool, reviewer = (demo.Ed25519PrivateKey.generate() for _ in range(2))
    model = single.learner(tool.public_key(), reviewer.public_key())
    store = demo.open_state(out / 'live.json', single.VERSION)
    public = [k.public_key().public_bytes(demo.Encoding.Raw, demo.PublicFormat.Raw).hex()
              for k in (tool, reviewer)]
    record = dict(public=public, stages={}, capture=single.study.digest(folder / 'roles.pt'))

    def snapshot(stage):
        copyfile(store.state_path, out / (stage + '.json'))
        record['stages'][stage] = store.state.ledger_head_hash
        print(stage, len(store.state.ledger_events), flush=True)

    def add(indices):
        refs = []
        for i in indices:
            row = rows[i]
            item = row['previous'], row['question'], row['expected']
            single.record(store, model, tool, reviewer, vectors, i, item)
            refs.append(store.state.ledger_events[-1]['event_id'])
        return refs

    simple = list(range(4)) + list(range(16, 20))
    initial = add(simple)
    snapshot('simple')
    additional = add(i for i in range(len(rows)) if i not in simple)
    snapshot('full')
    for refs, stage in [(additional, 'reverted'), (initial, 'empty')]:
        for key in refs:
            model.withdraw(store, key, reviewer)
        snapshot(stage)
    with (out / 'sources.json').open('xb') as stream:
        stream.write(single.feedback.canonical_payload(record))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    collect(parser.parse_args().folder)

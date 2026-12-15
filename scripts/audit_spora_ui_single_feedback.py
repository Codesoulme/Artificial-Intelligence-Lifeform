"""Stream unpaired corrections for a new min/max catalog, including conflicts and withdrawals."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
import sqlite3

import torch

from scripts import audit_spora_ui_transition_learning as study
from spora import research_ui_single_feedback as feedback


demo = study.audit.demo
host = study.audit.host
CATALOG = 'extrema-v1'
EFFECTS = ('minimum', 'maximum')
LABELS = ('最小值', '最大值')
VERSION = feedback.fingerprint([CATALOG, EFFECTS, LABELS])
SOURCES = (__file__, feedback.__file__, study.pooling.__file__,
           Path(feedback.__file__).with_name('research_transition_bank.py'),
           Path(feedback.__file__).with_name('research_ui_effects.py'))
REVIEWER = 'simulated-reviewer'
TRAIN = (
    (0, '仍用上回的办法。', 0), (1, '仍用上回的办法。', 1),
    (0, '换成另一个吧。', 1), (1, '换成另一个吧。', 0),
    (0, '只留下最大的那个。', 1), (1, '只留下最小的那个。', 0),
    (0, '我想看最低值。', 0), (1, '我想看最高值。', 1),
)
TEST = (
    ('跟前一次一样就好。', '跟前一次反过来吧。'),
    ('先别换，保留刚才的。', '不要刚才那个，给我另外一个。'),
    ('原来说要切换，现在还是照旧。', '原来说要照旧，现在还是切换一下。'),
    ('给我最小的数。', '给我最大的数。'),
    ('哪个数最低？', '哪个数最高？'),
    ('别取最大值，改成最小值。', '别取最小值，改成最大值。'),
)
QUESTIONS = sorted({q for _, q, _ in TRAIN} | {q for pair in TEST for q in pair})
STAGES = ('empty', 'first', 'uneven', 'full', 'conflict', 'resolved', 'withdrawn')


def execute(index, values):
    if type(index) is not int or index not in (0, 1) or len(set(values)) < 2:
        raise ValueError('Ambiguous extrema task')
    db = sqlite3.connect(':memory:')
    try:
        db.execute('CREATE TABLE series (x INTEGER)')
        db.executemany('INSERT INTO series VALUES (?)', [(v,) for v in values])
        actual = db.execute(('SELECT MIN(x) FROM series', 'SELECT MAX(x) FROM series')[index]).fetchone()[0]
    finally:
        db.close()
    if actual != (min(values), max(values))[index]:
        raise ValueError('Unexpected operation')
    return actual


def spec():
    children = []
    for j, label in enumerate(LABELS):
        children.append(dict(id=f'op{j}', type='button', props=dict(label=label), actions=[
            dict(id=f'select{j}', label=label, kind='submit', payload=dict(catalog=CATALOG, intent=EFFECTS[j]))]))
    return host.parse_generative_ui(dict(format=host.FORMAT, root=dict(id='controls', type='row',
                                                                      props={}, children=children)))


def click(session, index):
    session.render('terminal-markdown-v1')
    event = session.apply_action(f'op{index}', f'select{index}', ui_instance_id=session.current.ui_instance_id,
                                 requires_outcome=True)
    payload = event['payload']['declared_payload']
    operation = EFFECTS.index(payload['intent'])
    if payload['catalog'] != CATALOG or operation != index:
        raise ValueError('Wrong catalog action')
    execute(operation, [0, -7, 3, 14])
    session.record_outcome(event['event_id'], applied=True, state_code=EFFECTS[operation])


def learner(tool, reviewer):
    return feedback.SingleFeedback(CATALOG, EFFECTS, executor=tool, reviewer=reviewer,
                                   tool_name=demo.SIGNER, reviewer_name=REVIEWER)


def record(store, model, tool, reviewer, vectors, n, item, *, approve=True):
    previous, question, target = item
    root = f'case-{n}'
    session = host.GenerativeUISession(store)
    session.begin('比较数值。', spec(), ui_instance_id=root)
    click(session, previous)
    previous_signature = demo.sign(session, CATALOG, tool)
    prior = demo.LedgerEffects([(session, previous_signature)], **model.tool)
    old_action = session.current.pending_action_event_id
    session.revise(question, spec(), ui_instance_id=f'follow-{n}')
    click(session, target)
    signature = demo.sign(session, CATALOG, tool)
    live = demo.LedgerEffects([(session, signature)], **model.tool)
    if approve:
        model.confirm(store, root, EFFECTS[previous], question, vectors[question], signature, reviewer)
    return (live, session.current.pending_action_event_id), (prior, old_action)


def evaluate(model, vectors, *, extrapolate_one_class=False):
    rows = []
    for i, pair in enumerate(TEST):
        for previous in (0, 1):
            for j, question in enumerate(pair):
                expected = previous ^ j if i < 3 else j
                selected = model.choose(EFFECTS[previous], question, vectors[question],
                                        extrapolate_one_class=extrapolate_one_class)
                output = None if selected is None else execute(EFFECTS.index(selected), [8, -10, 22, 0])
                rows.append(dict(previous=previous, question=question, choice=selected, output=output,
                                 correct=output == (-10, 22)[expected]))
    summary = {}
    for name, batch in [('relative', rows[:12]), ('absolute', rows[12:])]:
        summary[name] = dict(exact=sum(r['correct'] for r in batch),
                             abstain=sum(r['choice'] is None for r in batch),
                             groups=sum(all(r['correct'] for r in batch[i:i+4]) for i in range(0, 12, 4)))
    practice = [model.choose(EFFECTS[p], q, vectors[q]) for p, q, _ in TRAIN]
    return dict(rows=rows, summary=summary, practice=practice,
                sources={k: [list(pair) for pair in b.sources] for k, b in model.banks.items()},
                blocked=sorted([list(k) for k in model.blocked]), head=model.head)


def save_snapshot(folder, stage, store, model, vectors):
    model.refresh(store, vectors)
    state = evaluate(model, vectors)
    state['unrestricted'] = evaluate(model, vectors, extrapolate_one_class=True)['summary']
    copyfile(store.state_path, folder / (stage + '.json'))
    torch.save({k: vars(v) for k, v in model.banks.items()}, folder / (stage + '.pt'))
    print(stage, state['summary'], state['practice'], flush=True)
    return state


def collect(folder, vectors):
    out = folder / 'snapshots'
    out.mkdir(exist_ok=False)
    tool, reviewer = (demo.Ed25519PrivateKey.generate() for _ in range(2))
    model = learner(tool.public_key(), reviewer.public_key())
    store = demo.open_state(out / 'current.json', VERSION)
    record(store, model, tool, reviewer, vectors, 'unconfirmed', TRAIN[0], approve=False)
    states = {}

    def save(stage):
        states[stage] = save_snapshot(out, stage, store, model, vectors)

    save('empty')
    records = {}
    for i in (0, 3, 4, 7, 1, 2, 5, 6):
        records[i] = record(store, model, tool, reviewer, vectors, i, TRAIN[i])
        if len(records) in (1, 4, 8):
            save({1: 'first', 4: 'uneven', 8: 'full'}[len(records)])
        else:
            model.refresh(store, vectors)
    contrary, _ = record(store, model, tool, reviewer, vectors, 'contrary', (0, TRAIN[0][1], 1))
    contrary_id = store.state.ledger_events[-1]['event_id']
    save('conflict')
    model.withdraw(store, contrary_id, reviewer)
    if contrary[0].suggest(CATALOG, 'maximum') != 'maximum':
        raise ValueError('Unconfirming changed execution evidence')
    save('resolved')
    for i, record_pair in records.items():
        live, action = record_pair[i % 2]
        live.withdraw(action, tool)
    save('withdrawn')
    public = [k.public_key().public_bytes(demo.Encoding.Raw, demo.PublicFormat.Raw).hex() for k in (tool, reviewer)]
    report = dict(format='spora-ui-single-feedback-v1', synthetic=True, public=public, states=states,
                  capture=study.digest(folder / 'vectors.pt'), cases=feedback.fingerprint([TRAIN, TEST]),
                  scripts={Path(f).name: study.digest(Path(f)) for f in SOURCES})
    (out / 'report.json').write_bytes(feedback.canonical_payload(report))


def features(folder, capture):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    texts = ['操作：最小值、最大值。\n请求：' + q for q in QUESTIONS]
    path = folder / 'vectors.pt'
    if capture:
        folder.mkdir(parents=True, exist_ok=False)
        vectors = study.pooling.extract([dict(question=q) for q in texts])['weighted']
        torch.save(dict(texts=texts, base=WEIGHT_SHA, vectors=vectors), path)
    data = torch.load(path, weights_only=True, map_location='cpu')
    if (data['base'] != WEIGHT_SHA or data['texts'] != texts or data['vectors'].shape != (len(texts), 1536)
            or not torch.isfinite(data['vectors']).all()):
        raise ValueError('Stale feature capture')
    return dict(zip(QUESTIONS, data['vectors'], strict=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    x = features(args.folder, args.capture)
    if not args.capture:
        collect(args.folder, x)

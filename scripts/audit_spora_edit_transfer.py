"""Independent comparisons from a common starting fact, with two question wordings."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_local_edits as audit
from scripts.run_spora_revision_pairs import read, save, file_sha256, journal_path
from spora.language_training import atomic_save
from spora.research_scoped_alias import ScopedAliasTrace
import torch
from torch.nn import functional as F


SOURCE = ROOT / 'runs/research/spora-local-edits-v1-20261214'
PIN = 'b30e3548e7df8056c72cf913af3cbeaa6fa2254ec25920cd4187a8bce8c067b4'
DATA = ROOT / 'data/spora-edit-transfer-v1.json'
GROUPS = ('alpha', 'beta')
STYLES = ('original', 'rephrased')
suite = audit.scope.suite
probe = audit.learn.source.probe


def fresh_rows(old, dev, data):
    used = {v for group in (old | dev).values() for _, a, b, _ in group for v in (a, b)}
    used.update(v for _, _, a, b, _ in probe.signal.cases() for v in (a, b))
    if data['scope'] != 'synthetic_only':
        raise ValueError('Invalid scope')
    entities = set()
    result = {}
    for g in GROUPS:
        triples = data[g]
        values = {v for _, _, *names in triples for v in names}
        names = {name for name, *_ in triples}
        if (len(values) != 36 or values & used or len(names) != 12 or names & entities
                or not all(isinstance(v, str) and v.strip() for v in values | names)
                or Counter(t[1] for t in triples) != {'residence': 6, 'occupation': 6}):
            raise ValueError(f'Overlapping or invalid {g}: {values & used}, {names & entities}')
        used.update(values)
        entities.update(names)
        result[g] = [(f, a, x, label) for _, f, a, b, c in triples for x, label in ((b, 'alias'), (c, 'change'))]
    return result


@torch.inference_mode()
def rephrased(chat, name, field, a, b):
    from scripts.deepseek_addressed_read import closed_think_inputs

    states = []
    for left, right in ((a, b), (b, a)):
        for one, two in (('只换了说法', '情况发生变化'), ('情况发生变化', '只换了说法')):
            question = (f'{name}的{probe.signal.FIELDS[field]}在两份登记中分别写成“{left}”和“{right}”。'
                        f'你认为这两份记录有什么区别？A：{one}。B：{two}。请选择 A 或 B。')
            inputs = closed_think_inputs(chat.tokenizer, question, chat.base.device)
            hidden = chat.base.model(**inputs, use_cache=False).last_hidden_state[0, -1]
            states.append(F.normalize(hidden.float().cpu(), dim=0))
    return F.normalize(torch.stack(states).mean(0), dim=0)


def encode(root, rows, data, inputs):
    root.mkdir(exist_ok=False)
    profile = root / 'isolated.pt'
    shutil.copyfile(suite.PARENT_PROFILE, profile)
    shutil.copyfile(suite.PARENT_JOURNAL, journal_path(profile))
    chat = suite.load_chat(profile)
    torch.cuda.reset_peak_memory_stats()
    hashes, times = {}, {}
    for g, cases in rows.items():
        for style in STYLES:
            key = g + '-' + style
            start = time.perf_counter()
            features = []
            for i, (field, a, b, _) in enumerate(cases):
                name = data[g][i // 2][0]
                x = (probe.feature(chat, field, a, b) if style == 'original'
                     else rephrased(chat, name, field, a, b))
                features.append(x)
            path = root / f'{key}.pt'
            atomic_save(torch.stack(features), path)
            hashes[key] = file_sha256(path)
            times[key] = time.perf_counter() - start
            print(key, 'encoded', len(features), round(times[key], 2), flush=True)
    if (chat.state.structured_text.revision != 3 or file_sha256(profile) != suite.FROZEN[suite.PARENT_PROFILE]
            or file_sha256(journal_path(profile)) != suite.FROZEN[suite.PARENT_JOURNAL]
            or file_sha256(DATA) != inputs['data'] or file_sha256(__file__) != inputs['script']):
        raise ValueError('Profile or protocol changed')
    save(root / 'features.json', dict(inputs=inputs, sha256=hashes, seconds=times,
         peak_gpu_bytes=torch.cuda.max_memory_allocated(), synthetic=True, publishable=False))


def projections(cases, triples, answers):
    counts = Counter()
    for i, ((field, a, b, truth), prediction) in enumerate(zip(cases, answers, strict=True)):
        # Each branch receives only one proposal. No label or sibling outcome reaches the writer.
        entity = triples[i // 2][0]
        trace = ScopedAliasTrace()
        trace.submit('base', entity, field, source='user_statement', action='observe', value=a)
        status = trace.submit('report', entity, field, source='user_statement', action='correct', value=b,
                              reference='base', signal=prediction['decision'])
        counts[status] += 1
        if status == 'corrected' and truth != 'change':
            counts['false_write'] += 1
        if status == 'pending' and truth == 'change':
            counts['missed'] += 1
        if trace.aliases or trace.current(entity, field).value != (b if status == 'corrected' else a):
            raise ValueError('Classification became alias evidence or changed unrelated value')
    return counts


def verify(root, rows, data, inputs, heads, pairs, shared, packet):
    manifest = read(root / 'features.json')
    if manifest['inputs'] != inputs:
        raise ValueError('Different features or inputs')
    reverse = audit.edits.fit_local(heads, pairs, reverse=True)
    details, stats, stability = {}, {}, {}
    dev = read(SOURCE / 'manifest.json')['stats']
    passed = not any(s['local']['lost'] for s in dev.values())
    for g, cases in rows.items():
        for style in STYLES:
            key = g + '-' + style
            path = root / f'{key}.pt'
            if file_sha256(path) != manifest['sha256'][key]:
                raise ValueError('Changed test feature')
            matrix = audit.load(path)
            if matrix.ndim != 2 or not torch.allclose(matrix.norm(dim=1), torch.ones(len(cases)), atol=1e-5):
                raise ValueError('Non-unit features')
            scores, predictions = audit.compare(cases, matrix, heads, shared, packet, reverse, paired=True)
            for arm, answers in predictions.items():
                counts = projections(cases, data[g], answers)
                if counts['false_write'] != scores[arm]['false_changes'] or counts['missed'] != scores[arm]['missed_changes']:
                    raise ValueError('Mismatched structure projection')
                scores[arm]['trace'] = counts
            local = scores['local']
            passed &= (local['lost'] == local['false_changes'] == local['missed_changes'] == 0
                       and all(local['correct'] > scores[a]['correct'] for a in ('parent', 'precedent', 'reversed')))
            stats[key], details[key] = scores, predictions
            print(key, {a: (r['correct'], r['lost'], r['both']) for a, r in scores.items()})
        stability[g] = {arm: sum(a['decision'] != b['decision'] for a, b in zip(
            details[g + '-original'][arm], details[g + '-rephrased'][arm], strict=True)) for arm in audit.ARMS}
    print('Wording flips', stability, 'screen', passed)
    save(root / 'predictions.json', details)
    save(root / 'result.json', dict(features=file_sha256(root / 'features.json'), stats=stats,
         predictions=file_sha256(root / 'predictions.json'), wording_flips=stability,
         screen_pass=passed, synthetic=True, publishable=False))


def run(root, stage):
    if file_sha256(SOURCE / 'manifest.json') != PIN:
        raise ValueError('Unbound frozen experiment')
    parent = read(SOURCE / 'manifest.json')
    inputs, old, dev, heads, pairs, shared = audit.sources()
    if inputs != parent['inputs'] or any(file_sha256(SOURCE / p) != h for p, h in parent['artifacts'].items()):
        raise ValueError('Changed parent')
    bundle = audit.load(SOURCE / 'local.pt')
    if bundle['sources'] != inputs or bundle['publishable'] or not bundle['synthetic']:
        raise ValueError('Invalid local packet')
    audit.check_packet(bundle['packet'], audit.edits.fit_local(heads, pairs))
    suite.verify()
    inputs = dict(parent=PIN, script=file_sha256(__file__), data=file_sha256(DATA),
                  probe=file_sha256(probe.__file__), prompt=file_sha256(ROOT / 'scripts/deepseek_addressed_read.py'),
                  runtime=file_sha256(ROOT / 'scripts/deepseek_spora_runtime_chat.py'))
    data = read(DATA)
    rows = fresh_rows(old, dev, data)
    if stage == 'encode':
        encode(root, rows, data, inputs)
    else:
        verify(root, rows, data, inputs, heads, pairs, shared, bundle['packet'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('encode', 'verify'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.output.resolve(), args.stage)
